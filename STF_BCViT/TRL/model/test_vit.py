from __future__ import annotations
import torch
import numpy as np
import matplotlib.pyplot as plt
import random
import yaml
from torch.utils.data import Dataset
import torch.nn as nn
import pandas as pd
from pathlib import Path
from datetime import datetime
from einops import rearrange

class TemporalDataset(Dataset):
    """Simplified temporal dataset for 2D sequences."""
    def __init__(self, u, token, slice_size=20, sub_t=1):
        # (n,t,H,W)
        self.u = torch.from_numpy(u).float()
        # (n,t,h,w)
        self.token = torch.from_numpy(token).long()
        self.slice_size = slice_size
        self.sub_t = sub_t

        self.u = self.u[:, ::self.sub_t]
        self.token = self.token[:, ::self.sub_t]
        self.available_t = self.u.shape[1] - self.slice_size
        self.length = self.u.shape[0] * self.available_t
    def __len__(self):
        return self.length

    def __getitem__(self, idx):

        idx_case = idx // self.available_t
        idx_t = idx % self.available_t
        images = self.u[idx_case, idx_t: idx_t + self.slice_size]
        tokens = self.token[idx_case, idx_t: idx_t + self.slice_size]

        # (s,H,W), (s,h,w)
        return images, tokens

class TemporalDatasetRandom(Dataset):
    """Simplified temporal dataset for 2D sequences."""
    def __init__(self, u, token, slice_size=20, sub_t=1, random_t=False):
        # (n,t,H,W)

        self.u = u.transpose(0, 1, 3, 2, 4, 5)
        self.u = torch.from_numpy(self.u).float()
        # (n,t,h,w)
        self.token = torch.from_numpy(token).long()
        self.slice_size = slice_size
        self.sub_t = sub_t
        self.random_t = random_t

        self.u = self.u[:,:,::self.sub_t]
        self.token = self.token[:,:,::self.sub_t]
        self.n_case, self.n_traj, self.n_time, self.states, self.H, self.W = self.u.shape
        self.len = self.n_case*self.n_traj
        self.u = self.u.reshape(self.len, self.n_time, self.states, self.H, self.W)
        self.token = self.token.reshape(self.len, self.n_time, self.H//16, self.W//16)
        self.available_t = self.n_time - slice_size + 1

    def __len__(self):
        return self.len

    def __getitem__(self, idx):

        if self.random_t:
            idx_t = np.random.randint(0, self.available_t)
        else:
            idx_t = 0
        images = self.u[idx, idx_t: idx_t + self.slice_size]
        tokens = self.token[idx, idx_t: idx_t + self.slice_size]

        # (s,H,W), (s,h,w)
        return images, tokens

class processData():
    """Simplified temporal dataset for 2D sequences."""
    def __init__(self, cfg):

        stats_path = cfg['infer']['stats_path']
        with open(stats_path, 'r', encoding='utf-8') as f:
            stats = yaml.safe_load(f)
        phy_max = np.zeros(4, dtype=np.float32)
        phy_min = np.zeros(4, dtype=np.float32)

        physics_names = ['density', 'pressure', 'velocity_x', 'velocity_y']
        for i, name in enumerate(physics_names):
            phy_max[i] = stats['global'][name]['max']
            phy_min[i] = stats['global'][name]['min']

        vmin = phy_min.reshape(1, 1, 4, 1, 1)
        vrange = (phy_max - phy_min).reshape(1, 1, 4, 1, 1)
        self.vmin_tensor = torch.tensor(vmin, dtype=torch.float32)
        self.vrange_tensor = torch.tensor(vrange, dtype=torch.float32)


    def postprocess(self, x_norm):
        # Apply inverse normalization
        device = x_norm.device
        vmin = self.vmin_tensor.to(device)
        vrange = self.vrange_tensor.to(device)
        return (x_norm + 1.0) * vrange / 2.0 + vmin


class ResultsManager:
    """Manages saving and organizing test results."""

    def __init__(self, base_dir:str="./results"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    def get_save_path(self, result_type, dataset_name, experiment_name=None):
        """Get standardized save path for different result types."""
        path = self.base_dir / result_type / dataset_name
        if experiment_name:
            path = path / experiment_name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def save_metrics(self, metrics_dict, dataset_name, experiment_name):
        """Save metrics to CSV with timestamp."""
        path = self.get_save_path("metrics", dataset_name, experiment_name)
        filename = f"metrics_{self.timestamp}.csv"

        df = pd.DataFrame(metrics_dict)
        df.to_csv(path / filename, index=False)
        return path / filename

    def save_predictions(self, predictions, ground_truth, context=None, dataset_name=None, experiment_name=None):
        """Save model predictions and ground truth."""
        path = self.get_save_path("predictions", dataset_name, experiment_name)

        np.save(path / f"predictions_{self.timestamp}.npy", predictions)
        np.save(path / f"ground_truth_{self.timestamp}.npy", ground_truth)
        if context is not None:
            np.save(path / f"context_{self.timestamp}.npy", context)

        return path

    def save_plot(self, predictions, ground_truth, dataset_name, experiment_name, config, cfg, loss):
        """Save matplotlib figure.
        """
        from matplotlib.colors import LinearSegmentedColormap
        bwr = LinearSegmentedColormap.from_list(
            'custom_bwr',
            ['blue', 'white', 'red']
        )
        path = self.get_save_path("plots", dataset_name, experiment_name)


        plt.figure(figsize=(8, 6))
        plt.bar(range(len(loss)), 100*loss, color='blue', alpha=0.7)
        plt.xlabel('Case Index')
        plt.ylabel('Average Relative L2 Error (%)')
        plt.title('Train: Average Relative L2 Error (%) per Case')
        plt.grid(True, alpha=0.3)
        plt.savefig(path / f"RelL2_plot_{self.timestamp}.jpg", dpi=600)
        plt.close()


        physics_names = ['density', 'pressure', 'velocity_x', 'velocity_y']
        cmaps = ['viridis', 'plasma', bwr, bwr]

        steps_toplot = config['infer']['t_slice_size'] - cfg["input_size"]
        n = random.randint(0, len(loss) - 1)
        filename = f"Case_{n}_insize{cfg['input_size']}_pred{steps_toplot}_{self.timestamp}.jpg"


        n_rows = 4 * 2
        n_cols = steps_toplot
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 5, n_rows * 1.8))


        if n_cols == 1:
            axes = axes[:, np.newaxis]

        for ch in range(4):
            row_pred = ch * 2
            row_gt = ch * 2 + 1
            cmap = cmaps[ch]

            for i in range(steps_toplot):
                snap = cfg["input_size"] + i

                vmin, vmax = np.min(ground_truth[n, snap, ch]), np.max(ground_truth[n, snap, ch])
                # Prediction
                im0 = axes[row_pred, i].imshow(
                    predictions[n, i, ch], cmap=cmap, aspect='auto', vmin=vmin, vmax=vmax
                )
                axes[row_pred, i].set_xticks([])
                axes[row_pred, i].set_yticks([])
                fig.colorbar(im0, ax=axes[row_pred, i], fraction=0.02, pad=0.02)
                if i == 0:
                    axes[row_pred, i].set_ylabel(
                        f'{physics_names[ch]}\nPred', fontsize=10, fontweight='bold'
                    )
                if ch == 0:
                    axes[row_pred, i].set_title(f't={snap + 1}', fontsize=11)

                # Ground Truth
                im1 = axes[row_gt, i].imshow(
                    ground_truth[n, snap, ch], cmap=cmap, aspect='auto', vmin=vmin, vmax=vmax
                )
                axes[row_gt, i].set_xticks([])
                axes[row_gt, i].set_yticks([])
                fig.colorbar(im1, ax=axes[row_gt, i], fraction=0.02, pad=0.02)
                if i == 0:
                    axes[row_gt, i].set_ylabel('GT', fontsize=10, fontweight='bold')

        # plt.suptitle(f'Case {n} | Input={cfg["input_size"]} | Predict={steps_toplot}',
        #              fontsize=14, fontweight='bold', y=1.01)
        plt.tight_layout()
        plt.savefig(path / filename, dpi=300, bbox_inches='tight')
        plt.close(fig)

        return path / filename
    
class RelativeL2(nn.Module):
    """Relative L2 loss function."""
    def forward(self, x, y):
        x = rearrange(x, "b ... -> b (...)")
        y = rearrange(y, "b ... -> b (...)")
        diff_norms = torch.linalg.norm(x - y, ord=2, dim=-1)
        y_norms = torch.linalg.norm(y, ord=2, dim=-1)
        return (diff_norms / y_norms).mean()

class VRMSE:
    ""

    @staticmethod
    def _to_torch(a: torch.Tensor | np.ndarray) -> torch.Tensor:
        if isinstance(a, torch.Tensor):
            return a
        if isinstance(a, np.ndarray):
            return torch.from_numpy(a)
        raise TypeError("Input must be torch.Tensor or numpy.ndarray")

    @staticmethod
    def eval_map(
        pred: torch.Tensor | np.ndarray,
        target: torch.Tensor | np.ndarray,
        eps: float = 1e-7,
    ) -> torch.Tensor:
        """
        Returns VRMSE reduced over (H,W) only: shape [B, T, C].
        """
        x = VRMSE._to_torch(pred)
        y = VRMSE._to_torch(target)

        if x.shape != y.shape:
            raise ValueError(f"pred and target must have same shape, got {x.shape} vs {y.shape}")
        if x.ndim != 5:
            raise ValueError(f"Expected shape [B,T,C,H,W] (ndim=5), got ndim={x.ndim}")

        spatial_dims = (-2, -1)  # H,W

        mse = torch.mean((x - y) ** 2, dim=spatial_dims)     # [B,T,C]
        var = torch.std(y, dim=spatial_dims) ** 2            # [B,T,C]
        vrmse_map = torch.sqrt(mse / (var + eps))            # [B,T,C]
        return vrmse_map

    @staticmethod
    def eval(
        pred: torch.Tensor | np.ndarray,
        target: torch.Tensor | np.ndarray,
        eps: float = 1e-7,
        reduce_t: bool = True,
        reduce_c: bool = True,
        reduce_b: bool = False,
    ) -> torch.Tensor:
        """
        Aggregate VRMSE.

        - If reduce_t=True and reduce_c=True and reduce_b=False -> output [B]
        - If reduce_b=True as well -> scalar
        - You can also set reduce_t/reduce_c to control output shape.

        Note: reduction is a simple mean over those dims.
        """
        vrmse_map = VRMSE.eval_map(pred, target, eps=eps)  # [B,T,C]

        # reduce over T and/or C -> keep B
        if reduce_t:
            vrmse_map = vrmse_map.mean(dim=1)  # over T -> [B,C]
        if reduce_c:
            vrmse_map = vrmse_map.mean(dim=-1) # over C -> [B] (or [B] if T already reduced)

        if reduce_b:
            vrmse_map = vrmse_map.mean()       # scalar

        return vrmse_map

def get_test_metrics_2d(loader, model, vqgan, data_process, t_size, input_size, token_offset=0, evaluate=[2,8]):
    """Simplified 2D test metrics computation for ViT (frame-by-frame generation)."""
    assert t_size > input_size, "t_size must be greater than input_size"
    rel_loss = RelativeL2()
    total_loss = 0
    total_vrmse = 0
    total_samples = 0
    loss_steps = []
    vrmse_steps = []
    all_predictions = []
    all_ground_truth = []

    i = 0
    with torch.no_grad():
        for images, tokens in loader:
            # images: (b, t, 4, H, W) - ground truth physical fields
            # tokens: (b, t, h, w) - tokenized sequences
            images = images.cuda()
            tokens = tokens.cuda()
            b, t, h, w = tokens.shape

            # Add token offset (if VQGAN codebook doesn't start at 0)
            sequences = tokens + token_offset

            # Use first input_size frames as context
            context_frames = sequences[:, :input_size, :, :]  # [b, input_size, h, w]

            # Generate predictions frame-by-frame using ViT
            rollout_len = t_size - input_size
            temperature = 0.1
            top_k = 100
            # top_p = 0.9

            # ViT's generate method: autoregressively generate frames
            generated_frames = model.generate(
                context_frames,
                num_frames=rollout_len,
                temperature=temperature,
                top_k=top_k,
                # top_p=top_p
            )  # [b, rollout_len, h, w]

            # Decode predictions using VQGAN
            # Remove token offset to get VQGAN codebook indices
            indices = generated_frames - token_offset  # [b, rollout_len, h, w]
            indices = rearrange(indices, 'b t h w -> (b t h w) 1')

            # Get quantized embeddings
            quantized_pred = vqgan.quantizer.embedding(indices)
            c = vqgan.quantizer.embedding_dim
            quantized_pred = rearrange(
                quantized_pred,
                '(b t h w) 1 c -> (b t) c h w',
                b=b, t=rollout_len, c=c, h=h, w=w
            )

            # Decode to physical space
            upred = vqgan.post_quant_conv(quantized_pred)
            upred = vqgan.decoder(upred)

            # Postprocess (denormalize)
            upred = data_process.postprocess(upred)

            # Reshape to [b, t, states, H, W]
            upred = rearrange(
                upred,
                '(b t) s h w -> b t s h w',
                b=b, t=rollout_len, s=4, h=h*16, w=w*16
            )

            # Compute metrics (only evaluate on specified time range)
            eval_start = evaluate[0] - 1  # 0-indexed
            eval_end = evaluate[1] if len(evaluate) > 1 else rollout_len

            pred_eval = upred[:, eval_start:eval_end]
            gt_eval = images[:, input_size+eval_start:input_size+eval_end]

            loss = rel_loss(pred_eval, gt_eval)
            vrmse = VRMSE.eval(pred_eval, gt_eval, reduce_b=True)

            loss_steps.append(loss.item())
            vrmse_steps.append(vrmse.item())
            total_loss += loss * b
            total_vrmse += vrmse * b
            total_samples += b

            # Store results
            all_predictions.append(upred.cpu().detach().numpy())
            all_ground_truth.append(images.cpu().detach().numpy())

            i += 1
            print(f"Processing batch {i}/{len(loader)}, vrmse: {vrmse.item():.2f}, l2 loss {100*loss.item():.2f}%")
            if i % 100 == 0:
                print(f"  Processed {i}/{len(loader)} batches")

    avg_loss = total_loss / total_samples
    avg_vrmse = total_vrmse / total_samples
    predictions = np.concatenate(all_predictions)
    ground_truth = np.concatenate(all_ground_truth)
    loss_steps = np.array(loss_steps)
    vrmse_steps = np.array(vrmse_steps)

    return avg_loss.item(), predictions, ground_truth, loss_steps, vrmse_steps, avg_vrmse.item()
