import torch
from torch.utils.data import Dataset, DataLoader, DistributedSampler
import numpy as np
import os

class VorticityDataset(Dataset):

    def __init__(self, cfg, mode='train', rank=0):
        ""
        self.npy_file_path = cfg[mode][mode+'_data_path']
        self.mode = mode

        if not os.path.exists(self.npy_file_path):
            raise FileNotFoundError(f"NPY file not found: {self.npy_file_path}")


        self.data = np.load(self.npy_file_path).astype(np.float32)
        mean_stds = np.load(cfg['data']['mean_stds_path']).astype(np.float32)

        self.data = self.data * mean_stds[1] + mean_stds[0]  # Denormalize, so that we use -1,1 normalization
        self.ksigma = 4
        self.W_MAX = mean_stds[0] + self.ksigma * mean_stds[1]
        self.W_MIN = mean_stds[0] - self.ksigma * mean_stds[1]
        self.data = self.preprocess(self.data)

        self.n_cases, self.n_time, self.H, self.W = self.data.shape


        self.total_samples = self.n_cases * self.n_time
        self.data = self.data.reshape(-1, 1, self.H, self.W)

        if rank == 0:
            print(f"Successfully loaded file from {self.npy_file_path},\n shape: {self.data.shape}")

    def preprocess(self, x):
        ""

        x = np.clip(x, self.W_MIN, self.W_MAX)



        x_norm = 2 * (x - self.W_MIN) / (self.W_MAX - self.W_MIN) - 1
        return x_norm
    def postprocess(self, x_norm):
        ""
        x = (x_norm + 1) * (self.W_MAX - self.W_MIN) / 2 + self.W_MIN
        return x

    def __len__(self):
        ""
        return self.total_samples

    def __getitem__(self, idx):


        tensor = torch.from_numpy(self.data[idx]).float()
        return tensor

def create_dataloader(cfg, mode='train', rank=0, world_size=1):
    """
    Create dataloader with DDP support.
    Uses DistributedSampler to split data across GPUs.
    """
    # With 1024GB memory, use 2-4 workers per GPU for optimal performance
    # Total workers = 2 × 4 GPUs = 8 workers
    num_workers = cfg[mode]['num_workers']

    dataset = VorticityDataset(cfg, mode=mode, rank=rank)
    if rank == 0:
        print(f"Number of {mode} samples: {len(dataset)}")
        print(f"Batch size per GPU: {cfg[mode]['batch_size']}")
        print(f"Global batch size: {cfg[mode]['batch_size'] * world_size}")

    # Use DistributedSampler for multi-GPU training
    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True if mode == 'train' else False,
        drop_last=False
    ) if world_size > 1 else None

    return DataLoader(
        dataset=dataset,
        batch_size=cfg[mode]['batch_size'],
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),  # Keep workers alive
        prefetch_factor=2 if num_workers > 0 else None,  # Prefetch 2 batches
    )


