"""
main training script for inference of vqgan
@wangliang
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"
import torch
import numpy as np
import yaml
from src.plot_loss import plot_loss_curves
import model.test_vqgan as test_vqgan
from model.VQGAN import VQGAN
from model.model_io import load_model

def load_config(config_path):
    print(f"Loading configuration from {config_path}")
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    print(f"Configuration loaded successfully.")
    print(config)
    return config

def infer_model(config, log_dir, pth_file):
    inference_dir = os.path.join(log_dir, 'inference_other_data')
    os.makedirs(inference_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    hidden_dim, codebook_size, codebook_dim = test_vqgan.get_model_config(log_dir)

    # Initialize model
    print("Loading model...")
    model = VQGAN(hidden_dim=hidden_dim, codebook_size=codebook_size, code_dim=codebook_dim).to(device)

    ckpt_dir = os.path.join(log_dir, 'checkpoints')
    load_model(model, os.path.join(ckpt_dir, pth_file), device)
    model.eval()
    # Inference
    print("Starting infer...")
    print(f"Inference results will be saved to {inference_dir}")


    data, n_cases, n_time, H, W = test_vqgan.load_other_data(config['data']['other_type_data_path_flapping'], config['image_size'])
    data_cy, n_cases_cy, n_time_cy, H_cy, W_cy = test_vqgan.load_other_data(config['data']['other_type_data_path_cylinder'], config['image_size'])


    relative_errors, embedding_indices = test_vqgan.evaluate_model(model, data, n_cases, n_time, H, W)

    relative_errors_test, embedding_indices_test = test_vqgan.evaluate_model(model, data_cy, n_cases_cy, n_time_cy, H_cy, W_cy)


    print(f"\nError Statistics - Flapping:")
    print(f"Mean relative L2 error: {np.mean(relative_errors):.6f}")
    print(f"Std relative L2 error: {np.std(relative_errors):.6f}")
    print(f"Min relative L2 error: {np.min(relative_errors):.6f}")
    print(f"Max relative L2 error: {np.max(relative_errors):.6f}")

    print(f"\nError Statistics - Cylinder:")
    print(f"Mean relative L2 error: {np.mean(relative_errors_test):.6f}")
    print(f"Std relative L2 error: {np.std(relative_errors_test):.6f}")
    print(f"Min relative L2 error: {np.min(relative_errors_test):.6f}")
    print(f"Max relative L2 error: {np.max(relative_errors_test):.6f}")


    usage_counts = test_vqgan.analyze_codebook_usage(embedding_indices, codebook_size=codebook_size)
    usage_counts_test = test_vqgan.analyze_codebook_usage(embedding_indices_test, codebook_size=codebook_size)


    import scipy.io as sio

    mat_data_dir = os.path.join(inference_dir, "error_data_other_data.mat")
    sio.savemat(mat_data_dir, {
        "relative_errors_flapping": relative_errors,
        "relative_errors_cylinder": relative_errors_test,
        "embedding_indices_flapping": embedding_indices,
        "embedding_indices_cylinder": embedding_indices_test,
        "codebook_usage_flapping": usage_counts,
        "codebook_usage_cylinder": usage_counts_test
    })

    print(f"\nAll results saved to {mat_data_dir}")
    print("Evaluation completed successfully!\nStart visualizing results...")


    visualize_cases = [0, 3, 6, 9, 12, 14]


    train_visualize_time = int(n_time * 3 / 4)
    print(f"\nVisualizing training data at time step: {train_visualize_time}")
    for case_idx in visualize_cases:
        if case_idx < n_cases:
            test_vqgan.visualize_reconstruction(model, data, case_idx, train_visualize_time, H, W, prefix="train_", save_dir=inference_dir)


    test_visualize_time = n_time_cy - 1
    print(f"\nVisualizing test data at time step: {test_visualize_time}")
    for case_idx in visualize_cases:
        if case_idx < n_cases_cy:
            test_vqgan.visualize_reconstruction(model, data_cy, case_idx, test_visualize_time, H_cy, W_cy, prefix="test_", save_dir=inference_dir)


    test_vqgan.plot_error_statistics(relative_errors, relative_errors_test, n_cases, n_time, n_cases_cy, n_time_cy, save_dir=inference_dir)
    test_vqgan.plot_codebook_usage(usage_counts, usage_counts_test, save_dir=inference_dir)




if __name__ == "__main__":
    config = load_config('configs/vqgan.yaml')
    log_dir = './outputs/vqgan/vqgan_rell2_Atten_qkN_gated_20260104_17_08_14/'

    infer_model(config, log_dir=log_dir, pth_file='model_epoch_400.pth')
