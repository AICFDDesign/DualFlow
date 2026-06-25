import torch
from torch.utils.data import Dataset, DataLoader, DistributedSampler
import numpy as np
import os
import json

class MHDDataset(Dataset):

    def __init__(self, cfg, mode='train', rank=0, random_crop=False, crop_size=None):
        ""
        self.npy_file_path = cfg[mode][mode+'_data_path']
        self.mode = mode
        self.random_crop = random_crop
        self.crop_size = crop_size

        if not os.path.exists(self.npy_file_path):
            raise FileNotFoundError(f"NPY file not found: {self.npy_file_path}")


        self.data = np.load(self.npy_file_path).astype(np.float32)
        physics_names = ['density', 'mag_x', 'mag_y', 'mag_z', 'vel_x', 'vel_y', 'vel_z']
        with open(cfg['data']['stats_path'], 'r') as f:
            stats = json.load(f)


        n_ch = 7
        self.phy_q01 = np.zeros(n_ch, dtype=np.float32)
        self.phy_q99 = np.zeros(n_ch, dtype=np.float32)

        for i, name in enumerate(physics_names):
            self.phy_q01[i] = stats['train']['channels'][name]['quantiles']['q01']
            self.phy_q99[i] = stats['train']['channels'][name]['quantiles']['q99']


        self.vmin = self.phy_q01.reshape(1, 1, n_ch, 1, 1, 1)
        self.vmax = self.phy_q99.reshape(1, 1, n_ch, 1, 1, 1)
        self.vrange = (self.phy_q99 - self.phy_q01).reshape(1, 1, n_ch, 1, 1, 1)


        self.vmin_tensor = torch.tensor(self.phy_q01, dtype=torch.float32).view(1, n_ch, 1, 1, 1)
        self.vmax_tensor = torch.tensor(self.phy_q99, dtype=torch.float32).view(1, n_ch, 1, 1, 1)
        self.vrange_tensor = torch.tensor(self.phy_q99 - self.phy_q01, dtype=torch.float32).view(1, n_ch, 1, 1, 1)

        self.n_cases, self.n_time, self.n_channels, self.D, self.H, self.W = self.data.shape


        if self.random_crop and self.crop_size is not None:
            if isinstance(self.crop_size, int):
                self.crop_size = (self.crop_size, self.crop_size, self.crop_size)
            assert len(self.crop_size) == 3, "crop_size must be (D, H, W) or single int"
            assert all(c <= s for c, s in zip(self.crop_size, [self.D, self.H, self.W])),\
                f"crop_size {self.crop_size} must be <= data size ({self.D}, {self.H}, {self.W})"


        self.total_samples = self.n_cases * self.n_time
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
            if x_norm.ndim == 5:  # (B, 7, D, H, W)
                vmin = self.phy_q01.reshape(1, 7, 1, 1, 1)
                vrange = (self.phy_q99 - self.phy_q01).reshape(1, 7, 1, 1, 1)
            else:
                vmin = self.vmin
                vrange = self.vrange
            return (x_norm + 1.0) * vrange / 2.0 + vmin

    def _random_crop_3d(self, frame):
        ""
        _, D, H, W = frame.shape
        crop_d, crop_h, crop_w = self.crop_size


        d_start = np.random.randint(0, D - crop_d + 1) if D > crop_d else 0
        h_start = np.random.randint(0, H - crop_h + 1) if H > crop_h else 0
        w_start = np.random.randint(0, W - crop_w + 1) if W > crop_w else 0


        cropped = frame[:,
                       d_start:d_start+crop_d,
                       h_start:h_start+crop_h,
                       w_start:w_start+crop_w]

        return cropped

    def __len__(self):
        ""
        return self.total_samples

    def __getitem__(self, idx):

        time_idx = idx % self.n_time
        case_idx = idx // self.n_time


        frame = self.data[case_idx, time_idx, :, :, :, :]


        if self.random_crop and self.crop_size is not None:
            frame = self._random_crop_3d(frame)

        tensor = torch.from_numpy(frame)
        return tensor

class MHDDatasetProcess():

    def __init__(self, cfg):
        ""
        physics_names = ['density', 'mag_x', 'mag_y', 'mag_z', 'vel_x', 'vel_y', 'vel_z']
        with open(cfg['data']['stats_path'], 'r') as f:
            stats = json.load(f)


        n_ch = 7
        self.phy_q01 = np.zeros(n_ch, dtype=np.float32)
        self.phy_q99 = np.zeros(n_ch, dtype=np.float32)

        for i, name in enumerate(physics_names):
            self.phy_q01[i] = stats['train']['channels'][name]['quantiles']['q01']
            self.phy_q99[i] = stats['train']['channels'][name]['quantiles']['q99']


        self.vmin = self.phy_q01.reshape(1, 1, n_ch, 1, 1, 1)
        self.vmax = self.phy_q99.reshape(1, 1, n_ch, 1, 1, 1)
        self.vrange = (self.phy_q99 - self.phy_q01).reshape(1, 1, n_ch, 1, 1, 1)


        self.vmin_tensor = torch.tensor(self.phy_q01, dtype=torch.float32).view(1, n_ch, 1, 1, 1)
        self.vmax_tensor = torch.tensor(self.phy_q99, dtype=torch.float32).view(1, n_ch, 1, 1, 1)
        self.vrange_tensor = torch.tensor(self.phy_q99 - self.phy_q01, dtype=torch.float32).view(1, n_ch, 1, 1, 1)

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
            if x_norm.ndim == 5:  # (B, 7, D, H, W)
                vmin = self.phy_q01.reshape(1, 7, 1, 1, 1)
                vrange = (self.phy_q99 - self.phy_q01).reshape(1, 7, 1, 1, 1)
            else:
                vmin = self.vmin
                vrange = self.vrange
            return (x_norm + 1.0) * vrange / 2.0 + vmin


def create_dataloader(cfg, mode='train', rank=0, world_size=1, random_crop=False, crop_size=None):
    ""
    num_workers = cfg[mode]['num_workers']

    dataset = MHDDataset(cfg, mode=mode, rank=rank, random_crop=random_crop, crop_size=crop_size)
    if rank == 0:
        print(f"Number of {mode} samples: {len(dataset)}")
        print(f"Batch size per GPU: {cfg[mode]['batch_size']}")
        print(f"Global batch size: {cfg[mode]['batch_size'] * world_size}")
        if random_crop and crop_size is not None:
            print(f"Random crop enabled: crop_size = {crop_size}")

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
