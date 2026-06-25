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

def load_data(data_path, stats_path, sub_t=1):
    ""
    print(f"Loading data from {data_path}")
    data = np.load(data_path).astype(np.float32)
    n_cases, n_traj, n_states, n_time, H, W = data.shape
    print(f"Data shape: Cases={n_cases}, Trajectories={n_traj}, States={n_states}, Time Steps={n_time}, Height={H}, Width={W}")


    import json
    with open(stats_path, 'r', encoding='utf-8') as f:
        stats = json.load(f)

    physics_names = ['density', 'pressure', 'velocity_x', 'velocity_y']
    phy_q01 = np.zeros(4, dtype=np.float32)
    phy_q99 = np.zeros(4, dtype=np.float32)
    for i, name in enumerate(physics_names):
        phy_q01[i] = stats['train']['channels'][name]['quantiles']['q01']
        phy_q99[i] = stats['train']['channels'][name]['quantiles']['q99']

    vmin = phy_q01.reshape(1, 1, 4, 1, 1, 1)
    vmax = phy_q99.reshape(1, 1, 4, 1, 1, 1)
    vrange = (phy_q99 - phy_q01).reshape(1, 1, 4, 1, 1, 1)


    data = np.clip(data, vmin, vmax)
    x = 2.0 * (data - vmin) / vrange - 1.0
    return x, n_cases, n_traj, n_states, n_time, H, W

def load_data_onlyclip(data_path, stats_path, sub_t=1):
    ""
    print(f"Loading data from {data_path}")
    data = np.load(data_path).astype(np.float32)
    n_cases, n_traj, n_states, n_time, H, W = data.shape
    print(f"Data shape: Cases={n_cases}, Trajectories={n_traj}, States={n_states}, Time Steps={n_time}, Height={H}, Width={W}")


    import json
    with open(stats_path, 'r', encoding='utf-8') as f:
        stats = json.load(f)

    physics_names = ['density', 'pressure', 'velocity_x', 'velocity_y']
    phy_q01 = np.zeros(4, dtype=np.float32)
    phy_q99 = np.zeros(4, dtype=np.float32)
    for i, name in enumerate(physics_names):
        phy_q01[i] = stats['train']['channels'][name]['quantiles']['q01']
        phy_q99[i] = stats['train']['channels'][name]['quantiles']['q99']

    vmin = phy_q01.reshape(1, 1, 4, 1, 1, 1)
    vmax = phy_q99.reshape(1, 1, 4, 1, 1, 1)
    vrange = (phy_q99 - phy_q01).reshape(1, 1, 4, 1, 1, 1)


    data = np.clip(data, vmin, vmax)
    data = 2.0 * (data - vmin) / vrange - 1.0
    x = data
    return x, n_cases, n_traj, n_states, n_time, H, W

def tokenize_dataset(vqgan, data, n_cases, n_traj, n_states, n_time, H, W, batch_size=32):
    print("Making tokenized dataset...")


    data_trans = data.transpose(0, 1, 3, 2, 4, 5)
    data_reshaped = data_trans.reshape(-1, n_states, H, W)
    dataloader = DataLoader(data_reshaped, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)


    all_embedding_indices = []

    h = H // 16
    w = W // 16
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
    all_embedding_indices = all_embedding_indices.reshape(n_cases, n_traj, n_time, h, w)

    return all_embedding_indices

def load_config(config_path):
    print(f"Loading configuration from {config_path}")
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    codebook_size = config['codebook']['codebook_size']
    config['model']['vocab_size'] = codebook_size 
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
        self.u = torch.from_numpy(self.u[:, :, ::self.sub_t]).long()
        self.n_case, self.n_traj, self.n_time, self.h, self.w = self.u.shape
        self.total_traj = self.n_case * self.n_traj
        self.u = self.u.reshape(-1, self.n_time, self.h, self.w)
        self.available_t = self.n_time - self.slice_size + 1
        self.length = self.total_traj * self.available_t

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
        self.n_cases, self.n_traj, self.n_time, self.h, self.w = self.u.shape

        if rank==0:
            print(f"Loaded data from {cfg[mode][mode+'_data_path']}, shape: {self.u.shape}")

        self.u = torch.from_numpy(self.u[:, :, ::self.sub_t]).long()
        self.u = self.u.reshape(-1, self.n_time, self.h, self.w)
        self.cases = self.u.shape[0]
        self.available_t = self.n_time - self.slice_size + 1
        self.length = self.cases * self.available_t

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        idx_case = idx % self.cases
        max_start = self.available_t
        start_idx = np.random.randint(0, max_start)
        images = self.u[idx_case, start_idx: start_idx + self.slice_size]
        return images

def worker_init_fn(worker_id):

    worker_seed = torch.initial_seed() % 2**32

    np.random.seed(worker_seed + worker_id)
    random.seed(worker_seed + worker_id)

def ddp_worker_init_fn(worker_id, rank):



    base_seed = torch.initial_seed() % 2**32




    final_seed = base_seed + worker_id + (rank * 1000)

    np.random.seed(final_seed)
    random.seed(final_seed)

def collate_fn_with_context(batch):
    """Collate function that returns dict with sequences and context_sequences."""
    sequences = torch.stack([item[0] for item in batch])  # [B, T, H, W]
    contexts = [item[1] for item in batch]
    if contexts[0] is not None:
        contexts = torch.stack(contexts)  # [B, K, T, H, W]
    else:
        contexts = None
    return {'sequences': sequences, 'context_sequences': contexts}

def create_TemporalDataloader(cfg, mode='train', rank=0, world_size=1):
    """
    Create dataloader .
    """
    num_workers = cfg[mode]['num_workers']

    dataset = TemporalDatasetRandom(cfg, mode=mode, rank=rank) if mode == 'train' else TemporalDataset(cfg, mode=mode, rank=rank)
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
