import torch
import numpy as np
import matplotlib.pyplot as plt
import random
from torch.utils.data import Dataset
import torch.nn as nn
import pandas as pd
from pathlib import Path
from datetime import datetime
from einops import rearrange
class TemporalDatasetWithContext(Dataset):
    """Simplified temporal dataset for 2D sequences."""
    def __init__(self, u, token, slice_size=20, num_context_images=5, sub_t=1):
        # (n,t,H,W)
        self.u = torch.from_numpy(u).float()
        # (n,t,h,w)
        self.token = torch.from_numpy(token).long()
        self.slice_size = slice_size
        self.num_context_images = num_context_images
        self.sub_t = sub_t
        self.random_t = False

    def __len__(self):
        return len(self.u)

    def __getitem__(self, idx):
        with torch.no_grad():
            images = self.u[idx, ::self.sub_t]
            tokens = self.token[idx, ::self.sub_t]

            start_index = 0
            min_index = (idx // 10) * 10  # 10 trajectories per environment
            max_index = min_index + 9
            max_start_index = images.shape[0] - self.slice_size
            start_index = np.random.randint(0, max_start_index + 1)
            # images = images[start_index: start_index + self.slice_size]
            tokens = tokens[start_index: start_index + self.slice_size]

            context_images = []
            context_tokens = []

            ctx_idx_list = [i for i in range(min_index, max_index + 1)]
            ctx_idx_list.remove(idx)
            random.shuffle(ctx_idx_list)

            for j in range(self.num_context_images):
                if self.random_t:
                    start_index = np.random.randint(0, max_start_index + 1)
                ctx_idx = ctx_idx_list[j]
                #(slice,H,W)
                context_images.append(self.u[ctx_idx, ::self.sub_t][start_index:start_index + self.slice_size])
                #(slice,h,w)
                context_tokens.append(self.token[ctx_idx, ::self.sub_t][start_index:start_index + self.slice_size])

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
        self.u = torch.from_numpy(u).float()
        # (n,t,h,w)
        self.token = torch.from_numpy(token).long()
        self.slice_size = slice_size
        self.sub_t = sub_t

        self.u = self.u[:, ::self.sub_t]
        self.token = self.token[:, ::self.sub_t]
    def __len__(self):
        return self.u.shape[0]

    def __getitem__(self, idx):

        idx_t = np.random.randint(0, self.u.shape[1] - self.slice_size + 1)
        images = self.u[idx, idx_t: idx_t + self.slice_size]
        tokens = self.token[idx, idx_t: idx_t + self.slice_size]

        # (s,H,W), (s,h,w)
        return images, tokens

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

    def save_plotWithContext(self, predictions, ground_truth, context, num_examples, dataset_name, experiment_name, config, cfg, loss):
        """Save matplotlib figure."""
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

        steps_toplot = config['infer']['t_slice_size'] - cfg["input_size"]
        n = random.randint(0, len(loss))
        filename = f"Case_{n}_insize{cfg['input_size']}_pred{steps_toplot}_example_{num_examples}_{self.timestamp}.jpg"
        total_r = 2+num_examples
        total_c = config['infer']['t_slice_size']
        fig, axes = plt.subplots(total_r, total_c, figsize=(total_c*4, total_r*4))


        if total_r == 1:
            axes = axes.reshape(1, -1)
        elif total_c == 1:
            axes = axes.reshape(-1, 1)

        for i in range(total_c):
            snap = cfg["input_size"]+i
            for j in range(num_examples):
                if i < context.shape[2]:
                    imctx = axes[j, i].imshow(context[n, j, i, 0], cmap=bwr, aspect='auto')
                    axes[j, i].set_title(f"example_{j} t={i}")
                    fig.colorbar(imctx, ax=axes[j, i], fraction=0.046)
                else:
                    axes[j, i].axis('off')

            j = total_r-2
            im0 = axes[j, i].imshow(ground_truth[n, i, 0], cmap=bwr, aspect='auto')
            axes[j, i].set_title(f"GT t={i}")
            fig.colorbar(im0, ax=axes[j, i], fraction=0.046)
            j = total_r-1
            if i < cfg["input_size"]:
                axes[j,i].axis('off')
            else:
                im1 = axes[j, i].imshow(predictions[n, i - cfg["input_size"]], cmap=bwr, aspect='auto')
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

def get_test_metrics_2d_withContext(loader, model, vqgan, t_size, input_size=1, num_examples=0):
    """Simplified 2D test metrics computation."""
    rel_loss = RelativeL2()
    total_loss = 0
    total_samples = 0
    all_predictions = []
    all_ground_truth = []
    all_context = []
    loss_steps = []
    i=0
    with torch.no_grad():
        for images, context_images, tokens, context_tokens in loader:
            b,_,_,H,W = images.shape
            h,w = tokens.shape[2], tokens.shape[3]
            images = images.cuda()


            sequences, context_sequences = tokens, context_tokens
            sequences = rearrange(sequences[:, :input_size], 'b t h w -> b (t h w)')
            context_sequences = rearrange(context_sequences, 'b k sl h w -> b k sl (h w)')

            # Build input sequence
            cat_context_seq = []
            for j in range(b):
                context_seq = [model.bos_token_id]
                for ex in range(num_examples):
                    context_seq.append(model.bot_token_id)
                    context_seq.extend(rearrange(context_sequences[j, ex, :t_size], 't h -> (t h)').tolist())
                    context_seq.append(model.eot_token_id)

                context_seq.append(model.bot_token_id)
                context_seq.extend(sequences[j].tolist())
                cat_context_seq.append(context_seq)

            input_ids = torch.tensor(cat_context_seq).cuda()

            rollout_len = t_size-input_size
            output_len = h*w*rollout_len
            max_length = output_len + input_ids.shape[1]

            temperature = 1.0
            output = model.model.generate(
                input_ids,
                max_length=max_length,
                temperature=temperature,
                num_return_sequences=1,
                do_sample=True,
            )

            # Decode predictions
            indices = rearrange(output[:, -output_len:], 'b (t h w)  -> (b t h w) 1' ,
                              t=rollout_len, h=h, w=w).cuda()
            quantized_pred = vqgan.quantizer.embedding(indices)
            c = vqgan.quantizer.embedding_dim
            quantized_pred = rearrange(quantized_pred, '(b t h w) 1 c -> (b t) c h w', b=b, t=rollout_len, c=c, h=h, w=w)

            upred = vqgan.post_quant_conv(quantized_pred)
            upred = vqgan.decoder(upred)
            upred = rearrange(upred, '(b t) 1 h w -> b t h w', b=b, t=rollout_len)

            # Compute loss
            loss = rel_loss(upred, images[:, input_size:, 0])
            loss_steps.append(loss.item())
            i += 1
            print(f"Processing batch {i}/{len(loader)}, l2 loss {100*loss.item():.2f}%")
            total_loss += loss * b
            total_samples += b

            # Store results
            all_predictions.append(upred.cpu().detach().numpy())
            all_ground_truth.append(images.cpu().detach().numpy())
            all_context.append(context_images[:, :num_examples].cpu().detach().numpy())

    avg_loss = total_loss / total_samples
    predictions = np.concatenate(all_predictions)
    ground_truth = np.concatenate(all_ground_truth)
    context = np.concatenate(all_context)
    loss_steps = np.array(loss_steps)

    return avg_loss.item(), predictions, ground_truth, context, loss_steps
