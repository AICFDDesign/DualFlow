import torch
from torch.utils.data import Dataset, DataLoader, DistributedSampler
import numpy as np
import os
import json

class TRLDataset(Dataset):

    def __init__(self, cfg, mode='train', rank=0):
        ""
        self.npy_file_path = cfg[mode][mode+'_data_path']
        self.mode = mode

        if not os.path.exists(self.npy_file_path):
            raise FileNotFoundError(f"NPY file not found: {self.npy_file_path}")

        self.data = np.load(self.npy_file_path).astype(np.float32)
        physics_names = ['density', 'pressure', 'velocity_x', 'velocity_y']
        with open(cfg['data']['stats_path'], 'r') as f:
            stats = json.load(f)


        self.phy_q01 = np.zeros(4, dtype=np.float32)
        self.phy_q99 = np.zeros(4, dtype=np.float32)

        for i, name in enumerate(physics_names):
            self.phy_q01[i] = stats['train']['channels'][name]['quantiles']['q01']
            self.phy_q99[i] = stats['train']['channels'][name]['quantiles']['q99']

        self.vmin = self.phy_q01.reshape(1, 1, 4, 1, 1, 1)
        self.vmax = self.phy_q99.reshape(1, 1, 4, 1, 1, 1)
        self.vrange = (self.phy_q99 - self.phy_q01).reshape(1, 1, 4, 1, 1, 1)

        self.vmin_tensor = torch.tensor(self.phy_q01, dtype=torch.float32).view(1, 4, 1, 1)
        self.vmax_tensor = torch.tensor(self.phy_q99, dtype=torch.float32).view(1, 4, 1, 1)
        self.vrange_tensor = torch.tensor(self.phy_q99 - self.phy_q01, dtype=torch.float32).view(1, 4, 1, 1)

        self.n_cases, self.n_traj, self.states, self.n_time, self.H, self.W = self.data.shape


        self.total_samples = self.n_cases * self.n_traj * self.n_time
        self.data = self.preprocess(self.data)

        if rank == 0:
            print(f"Successfully loaded file from {self.npy_file_path},\n shape: {self.data.shape}")

    def preprocess(self, x):
        ""

        x = np.clip(x, self.vmin, self.vmax)
        x_norm = 2.0 * (x - self.vmin) / self.vrange - 1.0
        return x_norm

    def postprocess(self, x_norm):
        ""
        if isinstance(x_norm, torch.Tensor):

            device = x_norm.device
            vmin = self.vmin_tensor.to(device)
            vrange = self.vrange_tensor.to(device)
            return (x_norm + 1.0) * vrange / 2.0 + vmin
        else:

            if x_norm.ndim == 4: # (B, 4, H, W)
                vmin = self.vmin.reshape(1, 4, 1, 1)
                vrange = self.vrange.reshape(1, 4, 1, 1)
            else:
                vmin = self.vmin
                vrange = self.vrange
            return (x_norm + 1.0) * vrange / 2.0 + vmin

    def __len__(self):
        ""
        return self.total_samples

    def __getitem__(self, idx):

        time_idx = idx % self.n_time
        rem = idx // self.n_time

        traj_idx = rem % self.n_traj
        case_idx = rem // self.n_traj

        frame = self.data[case_idx, traj_idx, :, time_idx, :, :].copy()
        tensor = torch.from_numpy(frame)
        return tensor

def create_dataloader(cfg, mode='train', rank=0, world_size=1):
    """
    Create dataloader with DDP support.
    Uses DistributedSampler to split data across GPUs.
    """

    num_workers = cfg[mode]['num_workers']

    dataset =TRLDataset(cfg, mode=mode, rank=rank)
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


