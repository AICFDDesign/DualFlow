import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from model.VQGAN import VQGAN
from torch.utils.data import DataLoader

from matplotlib.colors import LinearSegmentedColormap
bwr = LinearSegmentedColormap.from_list(
    'custom_bwr',
    ['blue', 'white', 'red']
)


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


TEST_DATA_PATH = "./Data/test_data.npy"
MEAN_STDS_PATH = "./Data/mean_stds.npy"
MODEL_PATH = "vqgan.pth"


RESULT_DIR = "test_results"
os.makedirs(RESULT_DIR, exist_ok=True)

def get_model_config(log_dir):
    # Read model parameters from output.log instead of config file
    log_file = os.path.join(log_dir, 'output.log')
    with open(log_file, 'r') as f:
        first_line = f.readline().strip()
    # Extract the JSON part from the log line
    import json
    config_json = first_line.split('[INFO] ')[1]
    # Replace single quotes with double quotes for valid JSON
    config_json = config_json.replace("'", '"')
    # log_config = json.loads(config_json)
    import ast
    log_config = ast.literal_eval(config_json)
    hidden_dim = log_config['gan']['hidden_dim']
    codebook_size = log_config['codebook']['codebook_size']
    codebook_dim = log_config['codebook']['codebook_dim']
    print(f"Model parameters: hidden_dim={hidden_dim}, codebook_size={codebook_size}, codebook_dim={codebook_dim}")
    return hidden_dim, codebook_size, codebook_dim

def load_data(data_path, mean_stds_path):
    ""
    print(f"Loading data from {data_path}")
    data = np.load(data_path)
    data = data.astype(np.float32)
    n_cases, n_time, H, W = data.shape
    print(f"Data shape: Cases={n_cases}, Time Steps={n_time}, Height={H}, Width={W}")


    mean_stds = np.load(mean_stds_path).astype(np.float32)


    data = data * mean_stds[1] + mean_stds[0]

    return data, n_cases, n_time, H, W


def calculate_l2_error(real, recon):
    ""
    real = real.view(real.size(0), -1)
    recon = recon.view(recon.size(0), -1)
    l2_norms = torch.norm(real - recon, p=2, dim=1)
    real_norms = torch.norm(real, p=2, dim=1)
    relative_errors = l2_norms / real_norms
    return relative_errors

def evaluate_model(vqgan, data_set, batch_size, n_cases, n_time):
    ""
    print("\nEvaluating model performance...")

    dataloader = DataLoader(data_set, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)


    all_relative_errors = []
    all_embedding_indices = []


    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            batch = batch.to(DEVICE)


            recon, _ = vqgan(batch)


            relative_errors = calculate_l2_error(batch, recon)
            all_relative_errors.extend(relative_errors.cpu().numpy())



            z = vqgan.encoder(batch)
            z = vqgan.pre_quant_conv(z)
            _, _, embedding_indices = vqgan.quantizer(z)
            all_embedding_indices.extend(embedding_indices.cpu().numpy())

            if (batch_idx + 1) % 10 == 0:
                print(f"Processed batch {batch_idx + 1}/{len(dataloader)}")


    all_relative_errors = np.array(all_relative_errors).reshape(n_cases, n_time)
    all_embedding_indices = np.array(all_embedding_indices).reshape(n_cases, n_time, -1)

    return all_relative_errors, all_embedding_indices

def analyze_codebook_usage(embedding_indices, codebook_size, inference_dir, mode):
    ""
    print("\nAnalyzing codebook usage...")


    flat_indices = embedding_indices.flatten()
    usage_counts = np.bincount(flat_indices, minlength=codebook_size)


    used_codes = np.sum(usage_counts > 0)
    usage_ratio = used_codes / codebook_size

    stats_lines = [
        f"Codebook size: {codebook_size}",
        f"Used codes: {used_codes} ({usage_ratio:.2%})",
        f"Average usage per code: {np.mean(usage_counts):.2f}",
        f"Max usage: {np.max(usage_counts)}",
        f"Min usage: {np.min(usage_counts)}",
    ]


    stats_file = os.path.join(inference_dir, mode + '_codebook_usage_stats.txt')
    with open(stats_file, 'w') as f:
        for line in stats_lines:
            print(line)
            f.write(line + '\n')

    print(f"Saved codebook usage stats to {stats_file}")

    return usage_counts

def visualize_reconstruction(vqgan, dataset, case_idx, time_idx, H, W, prefix="", save_dir=RESULT_DIR):
    # import cmocean.cm as cmo
    ""
    print(f"\nVisualizing reconstruction for case {case_idx}, time {time_idx}...")


    real_data = dataset.get_single_sample(case_idx, time_idx)
    real_tensor = real_data.clone().detach().unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        recon_tensor, _ = vqgan(real_tensor)


    real = real_tensor.squeeze().cpu().numpy()
    recon = recon_tensor.squeeze().cpu().numpy()
    error = real - recon


    fig, axes = plt.subplots(3, 1, figsize=(6, 9))
    v_max = np.max(real)
    v_min = -v_max

    im1 = axes[0].imshow(real, cmap=bwr, vmin=v_min, vmax=v_max)
    axes[0].set_title('Real Field')
    axes[0].axis('off')
    plt.colorbar(im1, ax=axes[0])

    im2 = axes[1].imshow(recon, cmap=bwr, vmin=v_min, vmax=v_max)
    axes[1].set_title('Reconstructed Field')
    axes[1].axis('off')
    plt.colorbar(im2, ax=axes[1])

    im3 = axes[2].imshow(error, cmap=bwr)
    axes[2].set_title('Error')
    axes[2].axis('off')
    plt.colorbar(im3, ax=axes[2])

    plt.tight_layout()
    save_path = os.path.join(save_dir, f"{prefix}reconstruction_case{case_idx}_time{time_idx}.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Saved visualization to {save_path}")

def plot_error_statistics(mat_data_dir, n_cases, n_time, n_cases_test, n_time_test, save_dir=RESULT_DIR):
    ""
    print("\nPlotting error statistics...")


    import scipy.io as sio
    mat_data = sio.loadmat(mat_data_dir)
    relative_errors = mat_data["relative_errors_train"]
    relative_errors_test = mat_data["relative_errors_test"]


    case_avg_errors = np.mean(relative_errors, axis=1)
    case_avg_errors_test = np.mean(relative_errors_test, axis=1)


    time_avg_errors = np.mean(relative_errors, axis=0)
    time_avg_errors_test = np.mean(relative_errors_test, axis=0)


    all_errors = relative_errors.flatten()
    all_errors_test = relative_errors_test.flatten()


    plt.figure(figsize=(15, 6))


    plt.subplot(1, 2, 1)
    plt.bar(range(n_cases), case_avg_errors, color='blue', alpha=0.7)
    plt.xlabel('Case Index')
    plt.ylabel('Average Relative L2 Error')
    plt.title('Train: Average Relative L2 Error per Case')
    plt.grid(True, alpha=0.3)


    plt.subplot(1, 2, 2)
    plt.bar(range(n_cases_test), case_avg_errors_test, color='red', alpha=0.7)
    plt.xlabel('Case Index')
    plt.ylabel('Average Relative L2 Error')
    plt.title('Test: Average Relative L2 Error per Case')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(save_dir, "error_per_case.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


    plt.figure(figsize=(15, 6))


    plt.subplot(1, 2, 1)
    plt.plot(range(n_time), time_avg_errors, color='blue', label='Train')
    plt.xlabel('Time Step')
    plt.ylabel('Average Relative L2 Error')
    plt.title('Train: Average Relative L2 Error per Time Step')
    plt.grid(True, alpha=0.3)
    plt.legend()


    plt.subplot(1, 2, 2)
    plt.plot(range(n_time_test), time_avg_errors_test, color='red', label='Test')
    plt.xlabel('Time Step')
    plt.ylabel('Average Relative L2 Error')
    plt.title('Test: Average Relative L2 Error per Time Step')
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()
    save_path = os.path.join(save_dir, "error_per_time_step.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


    plt.figure(figsize=(15, 6))


    plt.subplot(1, 2, 1)
    plt.hist(all_errors, bins=50, edgecolor='black', color='blue', alpha=0.7)
    plt.xlabel('Relative L2 Error')
    plt.ylabel('Frequency')
    plt.title('Train: Distribution of Relative L2 Errors')
    plt.grid(True, alpha=0.3)


    plt.subplot(1, 2, 2)
    plt.hist(all_errors_test, bins=50, edgecolor='black', color='red', alpha=0.7)
    plt.xlabel('Relative L2 Error')
    plt.ylabel('Frequency')
    plt.title('Test: Distribution of Relative L2 Errors')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(save_dir, "error_distribution.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print("Saved error statistics plots")

def plot_codebook_usage(mat_data_dir, save_dir=RESULT_DIR):
    ""
    print("\nPlotting codebook usage...")


    import scipy.io as sio
    mat_data = sio.loadmat(mat_data_dir)
    usage_counts = mat_data["codebook_usage_train"].flatten()
    usage_counts_test = mat_data["codebook_usage_test"].flatten()
    if usage_counts_test is None:

        plt.figure(figsize=(12, 6))
        plt.bar(range(len(usage_counts)), usage_counts, color='blue', alpha=0.7)
        plt.xlabel('Codebook Index')
        plt.ylabel('Usage Count')
        plt.title('Codebook Usage Distribution')
        plt.grid(True, alpha=0.3)
    else:

        plt.figure(figsize=(15, 6))


        plt.subplot(1, 2, 1)
        plt.bar(range(len(usage_counts)), usage_counts, color='blue', alpha=0.7)
        plt.xlabel('Codebook Index')
        plt.ylabel('Usage Count')
        plt.title('Train: Codebook Usage Distribution')
        plt.grid(True, alpha=0.3)


        plt.subplot(1, 2, 2)
        plt.bar(range(len(usage_counts_test)), usage_counts_test, color='red', alpha=0.7)
        plt.xlabel('Codebook Index')
        plt.ylabel('Usage Count')
        plt.title('Test: Codebook Usage Distribution')
        plt.grid(True, alpha=0.3)

        plt.tight_layout()

    save_path = os.path.join(save_dir, "codebook_usage.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Saved codebook usage plot to {save_path}")
