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
class TemporalDatasetWithContext(Dataset):
    """Simplified temporal dataset for 2D sequences."""
    def __init__(self, u, token, cfg, slice_size=20, num_context_images=5, sub_t=1):
        self.u = u.transpose(0, 1, 3, 2, 4, 5)
        # (9,1,101,4,128,384)
        self.case, self.traj, self.n_time, self.states, self.H, self.W = self.u.shape
        self.available_t = self.n_time - slice_size + 1
        self.u = torch.from_numpy(self.u).float()
        self.token = torch.from_numpy(token).long()
        #(9,1,101,8,24)
        self.slice_size = slice_size
        self.num_context_images = num_context_images
        self.sub_t = sub_t
        self.random_t = False
        self.u_train = np.load(cfg['data']['train_data_path'])
        self.token_train = np.load(cfg['infer']['train_data_path'])
        print(f"[Context] Loaded train data from {cfg['train']['train_data_path']}, shape: {self.u_train.shape}")
        self.u_train = self.u_train.transpose(0, 1, 3, 2, 4, 5)
        self.u_train = torch.from_numpy(self.u_train).float()
        self.token_train = torch.from_numpy(self.token_train).long()
        self.total_traj = self.case * self.traj
        self.length = self.total_traj * 1

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        images = self.u[idx, 0]
        tokens = self.token[idx, 0]

        start_index = 0
        max_start_index = self.available_t
        start_index = 0 #np.random.randint(0, max_start_index)
        images = images[start_index: start_index + self.slice_size]
        tokens = tokens[start_index: start_index + self.slice_size]

        context_images = []
        context_tokens = []


        for j in range(self.num_context_images):
            if self.random_t:
                start_index = np.random.randint(0, max_start_index)
            #(slice,H,W)
            context_images.append(self.u_train[idx, 7][start_index:start_index + self.slice_size])
            #(slice,h,w)
            context_tokens.append(self.token_train[idx, 7][start_index:start_index + self.slice_size])

        #(k,s,H,W)
        context_images = torch.stack(context_images)
        #(k,s,h,w)
        context_tokens = torch.stack(context_tokens)
        return images, context_images, tokens, context_tokens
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
    def __init__(self, u, token, slice_size=20, sub_t=1):
        # (n,t,H,W)

        self.u = u.transpose(0, 1, 3, 2, 4, 5)
        self.u = torch.from_numpy(self.u).float()
        # (n,t,h,w)
        self.token = torch.from_numpy(token).long()
        self.slice_size = slice_size
        self.sub_t = sub_t

        self.u = self.u[:,:,::self.sub_t]
        self.token = self.token[:,:,::self.sub_t]
        self.n_case, self.n_traj, self.n_time, self.states, self.H, self.W = self.u.shape
        self.len = self.n_case*self.n_traj
        self.u = self.u.reshape(self.len, self.n_time, self.states, self.H, self.W)
        self.token = self.token.reshape(self.len, self.n_time, self.H//16, self.W//16)

    def __len__(self):
        return self.len

    def __getitem__(self, idx):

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

    def save_predictions(self, predictions, ground_truth, context, dataset_name, experiment_name):
        """Save model predictions and ground truth."""
        path = self.get_save_path("predictions", dataset_name, experiment_name)

        np.save(path / f"predictions_{self.timestamp}.npy", predictions)
        np.save(path / f"ground_truth_{self.timestamp}.npy", ground_truth)
        np.save(path / f"context_{self.timestamp}.npy", context)

        return path

    def save_plot(self, predictions, ground_truth, dataset_name, experiment_name, config, cfg, loss):
        """Save matplotlib figure.
        predictions: (n, t_pred, 4, 128, 384)
        ground_truth: (n, t_total, 4, 128, 384)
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
    def save_plotWithContext(self, predictions, ground_truth, context, num_examples, dataset_name, experiment_name, config, cfg, loss):
        """Save matplotlib figure."""
        from matplotlib.colors import LinearSegmentedColormap
        bwr = LinearSegmentedColormap.from_list(
            'custom_bwr',
            ['blue', 'white', 'red']
        )
        path = self.get_save_path("plots", dataset_name, experiment_name)

        plt.figure(figsize=(10, 8))
        plt.bar(range(len(loss)), 100*loss, color='blue', alpha=0.7)
        plt.xlabel('Case Index')
        plt.ylabel('Average Relative L2 Error (%)')
        plt.title('Train: Average Relative L2 Error (%) per Case')
        plt.grid(True, alpha=0.3)
        plt.savefig(path / f"RelL2_plot_{self.timestamp}.jpg", dpi=600)
        plt.close()

        steps_toplot = config['infer']['t_slice_size'] - cfg["input_size"]
        n = random.randint(0, len(loss))
        filename = f"Case_{n}_insize{cfg['input_size']}_pred{steps_toplot}_example_{num_examples}_{self.timestamp}.jpg"
        total_r = 2+num_examples
        total_c = config['infer']['t_slice_size']
        fig, axes = plt.subplots(total_r, total_c, figsize=(total_c*3, total_r*1))

        # axes = axes.flatten()
        for i in range(total_c):
            snap = cfg["input_size"]+i
            for j in range(num_examples):
                imctx = axes[j, i].imshow(context[n, 0, i, 0], cmap='viridis', aspect='auto')
                axes[j, i].set_title(f"example_{j} t={i}")
                fig.colorbar(imctx, ax=axes[j, i], fraction=0.046)

            j = total_r-2
            im0 = axes[j, i].imshow(ground_truth[n, i, 0], cmap='viridis', aspect='auto')
            axes[j, i].set_title(f"GT t={i}")
            fig.colorbar(im0, ax=axes[j, i], fraction=0.046)
            j = total_r-1
            if i < cfg["input_size"]:
                axes[j,i].axis('off')
            else:
                im1 = axes[j, i].imshow(predictions[n, i - cfg["input_size"], 0], cmap='viridis', aspect='auto')
                axes[j, i].set_title(f"Pred t={i}")
                fig.colorbar(im1, ax=axes[j, i], fraction=0.046)
        plt.tight_layout()
        plt.savefig(path / filename, dpi=300)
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

class VorticityDataset(Dataset):
    import yaml

    def __init__(self, cfg, mode='train', rank=0):
        ""

        physics_names = ['density', 'pressure', 'velocity_x', 'velocity_y']
        with open(cfg['infer']['stats_path'], 'r', encoding='utf-8') as f:
            stats = yaml.safe_load(f)

        self.phy_max = np.zeros(4, dtype=np.float32)
        self.phy_min = np.zeros(4, dtype=np.float32)

        for i, name in enumerate(physics_names):
            self.phy_max[i] = stats['global'][name]['max']
            self.phy_min[i] = stats['global'][name]['min']

        self.vmin = self.phy_min.reshape(1, 1, 4, 1, 1, 1)
        self.vrange = (self.phy_max - self.phy_min).reshape(1, 1, 4, 1, 1, 1)

        self.vmin_tensor = torch.tensor(self.phy_min, dtype=torch.float32).view(1, 4, 1, 1)
        self.vrange_tensor = torch.tensor(self.phy_max - self.phy_min, dtype=torch.float32).view(1, 4, 1, 1)

        self.n_cases, self.n_traj, self.states, self.n_time, self.H, self.W = self.data.shape


        self.total_samples = self.n_cases * self.n_traj * self.n_time
        self.data = self.preprocess(self.data)

        if rank == 0:
            print(f"Successfully loaded file from {self.npy_file_path},\n shape: {self.data.shape}")

    def preprocess(self, x):
        ""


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






        # total = n_cases * n_traj * n_time


        time_idx = idx % self.n_time
        rem = idx // self.n_time


        traj_idx = rem % self.n_traj


        case_idx = rem // self.n_traj




        frame = self.data[case_idx, traj_idx, :, time_idx, :, :].copy()
        tensor = torch.from_numpy(frame)
        return tensor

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

def get_test_metrics_2d_withContext(loader, model, vqgan, data_process, t_size, input_size=1, num_examples=0):
    """Simplified 2D test metrics computation."""
    rel_loss = RelativeL2()
    total_loss = 0
    total_vrmse = 0
    total_samples = 0
    all_predictions = []
    all_ground_truth = []
    all_context = []
    loss_steps = []
    vrmse_steps = []
    i=0
    with torch.no_grad():
        for images, context_images, tokens, context_tokens in loader:
            b,_,_,H,W = images.shape
            h,w = tokens.shape[2], tokens.shape[3]
            # (b,s,H,W)
            # (b,k,sl,H,W)
            # (b,s,h,w)
            # (b,k,sl,h,w)
            images = images.cuda()

            sequences, context_sequences = tokens, context_tokens
            sequences = rearrange(sequences[:, :input_size], 'b t h w -> b (t h w)')
            context_sequences = rearrange(context_sequences[:,0], 'b t h w -> b t (h w)')

            # Build input sequence
            cat_context_seq = []
            for j in range(b):
                context_seq = [model.bos_token_id]
                for ex in range(num_examples):
                    context_seq.append(model.bot_token_id)
                    context_seq.extend(rearrange(context_sequences[j, :t_size], 't h -> (t h)').tolist())
                    context_seq.append(model.eot_token_id)

                context_seq.append(model.bot_token_id)
                context_seq.extend(sequences[j].tolist())
                cat_context_seq.append(context_seq)

            input_ids = torch.tensor(cat_context_seq).cuda()

            rollout_len = t_size-input_size
            output_len = h*w*rollout_len
            max_length = output_len + input_ids.shape[1]
            temperature = 0.1
            output = model.model.generate(
                input_ids,
                max_length=max_length,
                temperature=temperature,
                num_return_sequences=1,
                do_sample=True,
                bad_words_ids=[[512],[513],[514],[515],[516],[517],[518]]
            )

            # Decode predictions
            indices = rearrange(output[:, -output_len:], 'b (t h w)  -> (b t h w) 1' ,
                              t=rollout_len, h=h, w=w).cuda()
            quantized_pred = vqgan.quantizer.embedding(indices)
            c = vqgan.quantizer.embedding_dim
            quantized_pred = rearrange(quantized_pred, '(b t h w) 1 c -> (b t) c h w', b=b, t=rollout_len, c=c, h=h, w=w)

            upred = vqgan.post_quant_conv(quantized_pred)
            upred = vqgan.decoder(upred)
            upred = rearrange(upred, '(b t) s h w -> b t s h w', b=b, t=rollout_len,s=4,h=h*16,w=w*16)

            # Compute loss
            upred = data_process.postprocess(upred)
            images = data_process.postprocess(images)

            loss = rel_loss(upred, images[:, input_size:rollout_len+input_size])
            vrmse = VRMSE.eval(upred, images[:, input_size:rollout_len+input_size], reduce_b=True)
            loss_steps.append(loss.item())
            vrmse_steps.append(vrmse.item())
            i += 1
            print(f"Processing batch {i}/{len(loader)}, vrmse: {vrmse.item():.2f}, l2 loss {100*loss.item():.2f}%")
            total_loss += loss * b
            total_vrmse += vrmse * b
            total_samples += b

            # Store results
            all_predictions.append(upred.cpu().detach().numpy())
            all_ground_truth.append(images.cpu().detach().numpy())
            all_context.append(context_images.cpu().detach().numpy())

    avg_loss = total_loss / total_samples
    avg_vrmse = total_vrmse / total_samples
    predictions = np.concatenate(all_predictions)
    ground_truth = np.concatenate(all_ground_truth)
    context = np.concatenate(all_context)
    loss_steps = np.array(loss_steps)

    return avg_loss.item(), predictions, ground_truth, context, loss_steps, vrmse_steps, avg_vrmse.item()

def get_test_metrics_2d(loader, model, vqgan, data_process, t_size, input_size, evaluate=[2,8]):
    """Simplified 2D test metrics computation."""
    assert t_size > input_size, "t_size must be greater than input_size"
    rel_loss = RelativeL2()
    total_loss = 0
    total_vrmse = 0
    total_samples = 0
    loss_steps = []
    vrmse_steps = []
    all_predictions = []
    all_ground_truth = []

    i=0
    with torch.no_grad():
        for images, tokens in loader:
            # (b,t,H,W)
            # (b,t,h,w)
            images = images.cuda()
            h,w = tokens.shape[2], tokens.shape[3]

            sequences = tokens.cuda()
            sequences = rearrange(sequences[:, :input_size], 'b t h w -> b (t h w)')

            t = sequences.shape[-1]
            b = sequences.shape[0]
            device = sequences.device

            bos_token = torch.full((b, 1), model.bos_token_id, device=device)
            bot_token = torch.full((b, 1), model.bot_token_id, device=device)

            input_ids = torch.cat([
                bos_token, bot_token, sequences
            ], dim=1)


            # Generate predictions
            rollout_len = t_size-input_size
            output_len = h*w*rollout_len
            max_length = output_len + input_ids.shape[1]
            temperature = 0.1
            output = model.model.generate(
                input_ids,
                max_length=max_length,
                temperature=temperature,
                num_return_sequences=1,
                do_sample=True,
                bad_words_ids=[[1024],[1025],[1026],[1027],[1028],[1029],[1030]]
            )

            # Decode predictions
            indices = rearrange(output[:, -output_len:], 'b (t h w)  -> (b t h w) 1' ,
                              t=rollout_len, h=h, w=w).cuda()
            quantized_pred = vqgan.quantizer.embedding(indices)
            c = vqgan.quantizer.embedding_dim
            quantized_pred = rearrange(quantized_pred, '(b t h w) 1 c -> (b t) c h w', b=b, t=rollout_len, c=c, h=h, w=w)

            upred = vqgan.post_quant_conv(quantized_pred)
            upred = vqgan.decoder(upred)

            # Compute loss
            upred = data_process.postprocess(upred)

            upred = rearrange(upred, '(b t) s h w -> b t s h w', b=b, t=rollout_len,s=4,h=h*16,w=w*16)
            loss = rel_loss(upred[:,evaluate[0]-1:], images[:, input_size+evaluate[0]-1:rollout_len+input_size+evaluate[0]-1])
            vrmse = VRMSE.eval(upred[:,evaluate[0]-1:], images[:, input_size+evaluate[0]-1:rollout_len+input_size+evaluate[0]-1], reduce_b=True)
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

def get_test_metrics_2dCasual(loader, model, vqgan, t_size, input_size=1):
    """Simplified 2D test metrics computation."""
    assert t_size > input_size, "t_size must be greater than input_size"
    rel_loss = RelativeL2()
    total_loss = 0
    total_samples = 0
    loss_steps = []
    all_predictions = []
    all_ground_truth = []

    i=0
    with torch.no_grad():
        for images, tokens in loader:
            # (b,t,H,W)
            # (b,t,h,w)
            images = images.cuda()

            sequences = tokens.cuda()
            b,t,h,w = sequences.shape
            sequences = rearrange(sequences[:, :input_size], 'b t h w -> (b h w) t')

            bhw = sequences.shape[0]
            device = sequences.device

            bos_token = torch.full((bhw, 1), model.bos_token_id, device=device)
            bot_token = torch.full((bhw, 1), model.bot_token_id, device=device)

            input_ids = torch.cat([
                bos_token, bot_token, sequences
            ], dim=1)


            # Generate predictions
            rollout_len = t_size-input_size
            output_len = rollout_len
            max_length = output_len + input_ids.shape[1]

            output = model.model.generate(
                input_ids,
                max_length=max_length,
                num_return_sequences=1,
                do_sample=True,
                bad_words_ids=[[512],[513],[514],[515],[516],[517],[518],[519]]
            )

            # Decode predictions
            indices = rearrange(output[:, -output_len:], '(b h w) t  -> (b t h w) 1' ,
                              t=rollout_len, h=h, w=w).cuda()
            quantized_pred = vqgan.quantizer.embedding(indices)
            c = vqgan.quantizer.embedding_dim
            quantized_pred = rearrange(quantized_pred, '(b t h w) 1 c -> (b t) c h w', b=b, t=rollout_len, c=c, h=h, w=w)

            upred = vqgan.post_quant_conv(quantized_pred)
            upred = vqgan.decoder(upred)
            upred = rearrange(upred, '(b t) 1 h w -> b t h w', b=b, t=rollout_len)

            # Compute loss
            loss = rel_loss(upred, images[:, input_size:rollout_len+input_size])
            loss_steps.append(loss.item())
            total_loss += loss * b
            total_samples += b

            # Store results
            all_predictions.append(upred.cpu().detach().numpy())
            all_ground_truth.append(images.cpu().detach().numpy())

            i += 1
            print(f"Processing batch {i}/{len(loader)}, l2 loss {100*loss.item():.2f}%")
            if i % 100 == 0:
                print(f"  Processed {i}/{len(loader)} batches")

    avg_loss = total_loss / total_samples
    predictions = np.concatenate(all_predictions)
    ground_truth = np.concatenate(all_ground_truth)
    loss_steps = np.array(loss_steps)

    return avg_loss.item(), predictions, ground_truth, loss_steps

