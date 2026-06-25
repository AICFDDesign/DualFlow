import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from model.VQGAN import VQGAN
from torch.utils.data import DataLoader
import pyvista as pv

from matplotlib.colors import LinearSegmentedColormap
bwr = LinearSegmentedColormap.from_list(
    'custom_bwr',
    ['blue', 'white', 'red']
)


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


RESULT_DIR = "test_results"
os.makedirs(RESULT_DIR, exist_ok=True)

PHYSICS_NAMES = ['density', 'mag_x', 'mag_y', 'mag_z', 'vel_x', 'vel_y', 'vel_z']

def get_model_config(log_dir):
    # Read model parameters from output.log instead of config file
    log_file = os.path.join(log_dir, 'output.log')
    with open(log_file, 'r') as f:
        first_line = f.readline().strip()
    # Extract the JSON part from the log line
    import json
    import ast
    config_json = first_line.split('[INFO] ')[1]
    # Use ast.literal_eval to safely parse Python dict string
    try:
        log_config = ast.literal_eval(config_json)
    except:
        # Fallback: try JSON parsing with replacements
        config_json = config_json.replace("'", '"')
        config_json = config_json.replace('True', 'true')
        config_json = config_json.replace('False', 'false')
        config_json = config_json.replace('None', 'null')
        log_config = json.loads(config_json)
    hidden_dim = log_config['gan']['hidden_dim']
    codebook_size = log_config['codebook']['codebook_size']
    codebook_dim = log_config['codebook']['codebook_dim']
    print(f"Model parameters: hidden_dim={hidden_dim}, codebook_size={codebook_size}, codebook_dim={codebook_dim}")
    return hidden_dim, codebook_size, codebook_dim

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
    all_vrmse = []
    t_vrmse = [4, 5, 12, 30]
    delta_t = [1, 6, 17, 29]
    long_range_vrmse = np.zeros(4)

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            batch = batch.to(DEVICE)


            recon, _ = vqgan(batch)


            batch = data_set.postprocess(batch)
            recon = data_set.postprocess(recon)
            relative_errors = calculate_l2_error(batch, recon)


            B, C = batch.shape[:2]
            recon_flat = recon.view(B, C, -1)   # (B, 7, D*H*W)
            batch_flat = batch.view(B, C, -1)
            mse = ((recon_flat - batch_flat) ** 2).mean(dim=-1)  # (B, 7)
            var = batch_flat.var(dim=-1)  # (B, 7)
            vrmse = (mse / (var + 1e-7)).sqrt().mean(dim=-1)  # (B,)
            all_vrmse.extend(vrmse.cpu().numpy())

            all_relative_errors.extend(relative_errors.cpu().numpy())


            z = vqgan.encoder(batch)
            z = vqgan.pre_quant_conv(z)
            _, _, embedding_indices = vqgan.quantizer(z)
            all_embedding_indices.extend(embedding_indices.cpu().numpy())

            if (batch_idx + 1) % 10 == 0:
                print(f"Processed batch {batch_idx + 1}/{len(dataloader)}")


    all_relative_errors = np.array(all_relative_errors).reshape(n_cases, n_time)
    all_embedding_indices = np.array(all_embedding_indices).reshape(n_cases, n_time, -1)
    all_vrmse = np.array(all_vrmse).reshape(n_cases, n_time)
    for i in range(len(t_vrmse)):
        long_range_vrmse[i] = np.mean(all_vrmse[:, t_vrmse[i]:t_vrmse[i]+delta_t[i]])

    return all_relative_errors, all_embedding_indices, all_vrmse, long_range_vrmse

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

def visualize_reconstruction_3d(vqgan, dataset, case_idx, time_idx, prefix="", save_dir=RESULT_DIR):
    ""
    print(f"\nVisualizing 3D reconstruction for case {case_idx}, time {time_idx}...")


    data = dataset.data
    real_data = data[case_idx, time_idx, :, :, :, :]  # (7, D, H, W) = (7, 64, 64, 64)
    real_tensor = torch.tensor(real_data).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        recon_tensor, _ = vqgan(real_tensor)
    # real_tensor = dataset.postprocess(real_tensor)
    # recon_tensor = dataset.postprocess(recon_tensor)


    real = real_tensor.squeeze().cpu().numpy()      # (7, 64, 64, 64)
    recon = recon_tensor.squeeze().cpu().numpy()     # (7, 64, 64, 64)
    # error = real - recon


    real_density = real[0]      # (64, 64, 64)
    recon_density = recon[0]    # (64, 64, 64)
    # error_density = error[0]    # (64, 64, 64)


    def normalize_data(data):
        data_min, data_max = data.min(), data.max()
        if data_max - data_min < 1e-8:
            return np.zeros_like(data)
        return (data - data_min) / (data_max - data_min)

    real_norm = normalize_data(real_density)
    recon_norm = normalize_data(recon_density)

    # error_abs_max = max(np.abs(error_density).max(), 1e-8)



    grid_real = pv.wrap(real_norm)
    grid_recon = pv.wrap(recon_norm)
    # grid_error = pv.wrap(error_norm)


    opacity = [0.0, 0.3, 0.5, 0.7]


    plotter = pv.Plotter(shape=(1, 2),
                        off_screen=True,
                        border=False,
                        window_size=[700, 385])


    plotter.subplot(0, 0)
    plotter.add_volume(
        grid_real,
        cmap='RdPu',
        opacity=opacity,
        shade=True,
        diffuse=0.9,
        specular=0.5,
        ambient=0.5,
        show_scalar_bar=False
    )
    plotter.add_text("Truth", position='upper_edge', font_size=14, color='black')
    plotter.camera_position = 'iso'
    plotter.set_background("white")


    plotter.subplot(0, 1)
    plotter.add_volume(
        grid_recon,
        cmap='RdPu',
        opacity=opacity,
        shade=True,
        diffuse=0.9,
        specular=0.5,
        ambient=0.5,
        show_scalar_bar=False
    )
    plotter.add_text("VQGAN Recon.", position='upper_edge', font_size=14, color='black')
    plotter.camera_position = 'iso'
    plotter.set_background("white")

    # _ = plotter.add_scalar_bar(
    #     title="",
    #     title_font_size=12,
    #     label_font_size=10,
    #     fmt='%10.1f',
    #     position_x=0.0
    # )


    # plotter.subplot(0, 2)
    # plotter.add_volume(
    #     grid_error,
    #     cmap='RdPu',
    #     opacity=opacity,
    #     shade=True,
    #     diffuse=0.9,
    #     specular=0.5,
    #     ambient=0.5
    # )
    # plotter.add_text("Error", position='upper_edge', font_size=12, color='black')
    # plotter.camera_position = 'iso'
    # plotter.set_background("white")


    save_path = os.path.join(save_dir, f"{prefix}reconstruction_3d_case{case_idx}_time{time_idx}.png")
    plotter.screenshot(save_path, scale=2)
    plotter.close()

    print(f"Saved 3D volume rendering to {save_path}")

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


if __name__ == "__main__":
    pass
