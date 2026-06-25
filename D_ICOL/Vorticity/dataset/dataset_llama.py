from torch.utils.data import Dataset, DataLoader
import numpy as np
import torch
import torch.nn as nn
from einops import rearrange
import random
from functools import partial
from torch.utils.data import DistributedSampler
import yaml
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_data(data_path):
    ""
    print(f"Loading data from {data_path}")
    data = np.load(data_path)
    data = data.astype(np.float32)
    n_cases, n_time, one_channel, H, W = data.shape
    print(f"Data shape: Cases={n_cases}, Time Steps={n_time}, Height={H}, Width={W}")
    return data, n_cases, n_time, H, W

def tokenize_dataset(vqgan, data, n_cases, n_time, H, W, batch_size=32):
    print("Making tokenized dataset...")


    data_reshaped = data.reshape(-1, 1, H, W)
    dataloader = DataLoader(data_reshaped, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)


    all_embedding_indices = []

    h = H // 4  
    w = W // 4
    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            batch = batch.to(DEVICE)
            n = batch.shape[0]

            z = vqgan.encoder(batch)
            z = vqgan.pre_quant_conv(z)
            _, _, embedding_indices = vqgan.quantizer(z)
            embedding_indices = rearrange(embedding_indices, '(n h w) 1-> n h w', n=n, h=h, w=w)
            all_embedding_indices.extend(embedding_indices.cpu().numpy())

            if (batch_idx + 1) % 100 == 0:
                print(f"Processed batch {batch_idx + 1}/{len(dataloader)}")


    all_embedding_indices = np.concatenate(all_embedding_indices, axis=0)
    all_embedding_indices = all_embedding_indices.reshape(n_cases, n_time, h, w)

    return all_embedding_indices

def load_config(config_path):
    print(f"Loading configuration from {config_path}")
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    codebook_size = config['codebook']['codebook_size']
    config['model']['vocab_size'] = codebook_size + 8
    config['model']['bos_token_id'] = codebook_size
    config['model']['eos_token_id'] = codebook_size + 1
    config['model']['context_token_id'] = codebook_size + 2
    config['model']['input_token_id'] = codebook_size + 3
    config['model']['target_token_id'] = codebook_size + 4
    config['model']['bot_token_id'] = codebook_size + 5
    config['model']['eot_token_id'] = codebook_size + 6
    config['model']['pad_token_id'] = codebook_size + 7
    print(f"Configuration loaded successfully.")
    return config

class TemporalDataset(Dataset):
    def __init__(self, cfg, mode='train', rank=0):
        self.cfg = cfg
        self.slice_size = cfg[mode]['t_slice_size']
        self.sub_t = cfg[mode]['sub_t']

        self.u = np.load(cfg[mode][mode+'_data_path'])
        if rank==0:
            print(f"Loaded data from {cfg[mode][mode+'_data_path']}, shape: {self.u.shape}")
        self.u = torch.from_numpy(self.u[:, ::self.sub_t]).long()
        self.cases = self.u.shape[0]
        self.available_t = self.u.shape[1] - self.slice_size + 1
        self.length = self.cases * self.available_t

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        case_idx = idx // self.available_t
        start_idx = idx % self.available_t
        images = self.u[case_idx, start_idx: start_idx + self.slice_size]
        return images

class TemporalDatasetRandom(Dataset):
    def __init__(self, cfg, mode='train', rank=0):
        self.cfg = cfg
        self.slice_size = cfg[mode]['t_slice_size']
        self.sub_t = cfg[mode]['sub_t']

        self.u = np.load(cfg[mode][mode+'_data_path'])
        if rank==0:
            print(f"Loaded data from {cfg[mode][mode+'_data_path']}, shape: {self.u.shape}")
        self.u = torch.from_numpy(self.u[:, ::self.sub_t]).long()
        self.cases = self.u.shape[0]
        self.available_t = self.u.shape[1] - self.slice_size + 1
        self.length = self.cases * 50

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        idx_case = idx % self.cases
        max_start = self.available_t
        start_idx = np.random.randint(0, max_start)
        images = self.u[idx_case, start_idx: start_idx + self.slice_size]
        return images

class TemporalDatasetWithContext(Dataset):
    '''
    Reference: https://github.com/LouisSerrano/zebra/blob/main/zebra/utils/data.py#L241
    '''
    def __init__(self, cfg, mode='train', rank=0):
        self.cfg = cfg
        self.slice_size = cfg[mode]['t_slice_size']
        self.num_context_trajectories = cfg[mode]['num_context_trajectories']
        self.subsampling_t = cfg[mode]['sub_t']

        self.u = np.load(cfg[mode][mode+'_data_path'])
        if rank==0:
            print(f"Loaded data from {cfg[mode][mode+'_data_path']}, shape: {self.u.shape}")
        self.u = torch.from_numpy(self.u).long()
        self.random_t = False

    def __len__(self):
        return len(self.u)

    def __getitem__(self, idx):
        sub_t = self.subsampling_t
        images = self.u[idx, ::sub_t] # self.subsampling_t

        max_start_index = images.shape[0] - self.slice_size
        if max_start_index < 0:
            raise ValueError("Slice size is larger than the sequence length.")
        start_index = np.random.randint(0, max_start_index + 1)
        images = images[start_index:start_index + self.slice_size]

        min_index = (idx // 10)*10 # we have 10 trajectories per environment
        max_index = min_index + 9

        context_images = []
        max_start_index = images.shape[0] - self.slice_size # WARNING test ongoing
        ctx_idx_list = [i for i in range(min_index, max_index+1)]
        ctx_idx_list.remove(idx)
        random.shuffle(ctx_idx_list)
        for j in range(self.num_context_trajectories):
            if self.random_t:
                start_index = np.random.randint(0, max_start_index + 1)  # WARNING test ongoing
            ctx_idx = ctx_idx_list[j]
            context_images.append(self.u[ctx_idx, ::sub_t][start_index:start_index + self.slice_size])

        context_images = torch.stack(context_images)

        # (t,h,w), (num_context_trajectories,t,h,w)
        return images, context_images

def worker_init_fn(worker_id):

    worker_seed = torch.initial_seed() % 2**32

    np.random.seed(worker_seed + worker_id)
    random.seed(worker_seed + worker_id)

def ddp_worker_init_fn(worker_id, rank):

    base_seed = torch.initial_seed() % 2**32
    final_seed = base_seed + worker_id + (rank * 1000)
    np.random.seed(final_seed)
    random.seed(final_seed)

def create_TemporalDataloaderWithContext(cfg, mode='train', rank=0, world_size=1):
    """
    Create dataloader .
    """
    num_workers = cfg[mode]['num_workers']

    dataset = TemporalDatasetWithContext(cfg, mode=mode, rank=rank)
    sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True if mode=='train' else False,
            drop_last=False
        ) if world_size > 1 else None
    return DataLoader(
        dataset=dataset,
        batch_size=cfg[mode]['batch_size'],
        shuffle=(sampler is None),
        sampler=sampler if world_size > 1 else None,
        num_workers=cfg[mode]['num_workers'],
        pin_memory=True,
        worker_init_fn=worker_init_fn if world_size == 1 else partial(ddp_worker_init_fn, rank=rank),
        prefetch_factor=2 if num_workers > 0 else None,
    )
