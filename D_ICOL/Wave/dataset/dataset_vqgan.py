import torch
from torch.utils.data import Dataset, DataLoader, DistributedSampler
import numpy as np
import os

class WaveDataset(Dataset):
    ""

    def __init__(self, cfg, mode='train', rank=0, smooth=False):
        self.mode = mode
        self.npy_file_path = cfg[mode][mode + '_data_path']
        self.flatten_time = cfg['data'].get('flatten_time', True)

        if not os.path.exists(self.npy_file_path):
            raise FileNotFoundError(f"NPY file not found: {self.npy_file_path}")


        self.data = np.load(self.npy_file_path).astype(np.float32)
        self.n_cases, self.n_time = self.data.shape[0], self.data.shape[1]
        self.H, self.W = self.data.shape[3], self.data.shape[4]


        if self.flatten_time:
            self.total_samples = self.n_cases * self.n_time
        else:
            self.total_samples = self.n_cases

        if rank == 0:
            print(f"Loaded npy: {self.npy_file_path}, shape: {self.data.shape}, "
                  f"flatten_time: {self.flatten_time}, total_samples: {self.total_samples}, "
                  f"range: [{self.data.min():.4f}, {self.data.max():.4f}]")

    def __len__(self):
        return self.total_samples

    def __getitem__(self, idx):
        if self.flatten_time:
            case_idx = idx // self.n_time
            time_idx = idx % self.n_time
            return torch.from_numpy(self.data[case_idx, time_idx]).float()
        else:
            return torch.from_numpy(self.data[idx]).float()
    def get_single_sample(self, idx_case, idx_time):
        ""
        if self.flatten_time:
            return torch.from_numpy(self.data[idx_case, idx_time]).float()
        else:
            return torch.from_numpy(self.data[idx_case]).float()


def create_dataloader(cfg, mode='train', rank=0, world_size=1):
    """
    Create dataloader with DDP support.
    Uses DistributedSampler to split data across GPUs.
    """

    dataset_type = cfg['data'].get('dataset_type', 'numpy')

    num_workers = cfg[mode]['num_workers']

    dataset = WaveDataset(cfg, mode=mode, rank=rank)

    if rank == 0:
        print(f"Dataset type: {dataset_type}")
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
        persistent_workers=(num_workers > 0),
        prefetch_factor=2 if num_workers > 0 else None,
    )


