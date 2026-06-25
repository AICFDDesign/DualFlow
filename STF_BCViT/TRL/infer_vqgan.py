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
from model.ema import EMA
from dataset.dataset_vqgan import TRLDataset

def load_config(config_path):
    print(f"Loading configuration from {config_path}")
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    print(f"Configuration loaded successfully.")
    print(config)
    return config

def infer_model(config, log_dir, pth_file):
    inference_dir = os.path.join(log_dir, 'inference')
    os.makedirs(inference_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    hidden_dim, codebook_size, codebook_dim = test_vqgan.get_model_config(log_dir)

    # Initialize model
    print("Loading model...")
    model = VQGAN(4, hidden_dim=hidden_dim, codebook_size=codebook_size, code_dim=codebook_dim).to(device)

    ckpt_dir = os.path.join(log_dir, 'checkpoints')

    # Test 1: Load without EMA (original training weights)
    print("\n=== Testing with ORIGINAL training weights ===")
    load_model(model, os.path.join(ckpt_dir, pth_file), device)
    model.eval()

    # ema = EMA(model, decay=0.9999)
    # load_model(model, os.path.join(ckpt_dir, pth_file), device, ema=ema)
    # ema.apply_shadow()
    # model.eval()
    # Inference
    print("Starting infer...")
    print(f"Inference results will be saved to {inference_dir}")


    dataset_train  = TRLDataset(config, mode='train')
    n_cases, n_traj, n_state, n_time, H, W = dataset_train.n_cases, dataset_train.n_traj, dataset_train.states, dataset_train.n_time, dataset_train.H, dataset_train.W
    dataset_test  = TRLDataset(config, mode='test')
    n_cases_test, n_traj_test, n_state_test, n_time_test, H_test, W_test = dataset_test.n_cases, dataset_test.n_traj, dataset_test.states, dataset_test.n_time, dataset_test.H, dataset_test.W

    mat_data_dir = analyzemodel(model, dataset_train, 128, n_cases*n_traj, n_time,
                 dataset_test, n_cases_test*n_traj_test, n_time_test, codebook_size, inference_dir)

    print("Evaluation completed successfully!\nStart visualizing results...")



    recon_visu(model, dataset_train, dataset_test, n_cases, n_time, H, W, n_cases_test, n_time_test, H_test, W_test, inference_dir)


    test_vqgan.plot_error_statistics(mat_data_dir, n_cases*n_traj, n_time, n_cases_test*n_traj_test, n_time_test, save_dir=inference_dir)
    test_vqgan.plot_codebook_usage(mat_data_dir, save_dir=inference_dir)


def analyzemodel(model, dataset_train, batch_size, n_cases, n_time,
                 dataset_test, n_cases_test, n_time_test, codebook_size, inference_dir):
    import scipy.io as sio
    mat_data_dir = os.path.join(inference_dir, "error_embedInd_CodeUsage.mat")
    if os.path.exists(mat_data_dir):
        print(f"Analysis results already exist at {mat_data_dir}, skipping analysis.")
        return mat_data_dir

    relative_errors, embedding_indices, all_vrmse, long_range_vrmse = test_vqgan.evaluate_model(model, dataset_train, batch_size, n_cases, n_time)

    relative_errors_test, embedding_indices_test, all_vrmse_test, long_range_vrmse_test = test_vqgan.evaluate_model(model, dataset_test, batch_size, n_cases_test, n_time_test)


    stats_file = os.path.join(inference_dir, "error_statistics.txt")
    with open(stats_file, 'w') as f:
        lines = [
            "\nError Statistics - Train:",
            f"Mean relative L2 error: {np.mean(relative_errors):.6f}",
            f"Std relative L2 error: {np.std(relative_errors):.6f}",
            f"Min relative L2 error: {np.min(relative_errors):.6f}",
            f"Max relative L2 error: {np.max(relative_errors):.6f}",
            f"on long-range VRMSE: {long_range_vrmse}",
            "\nError Statistics - Test:",
            f"Mean relative L2 error: {np.mean(relative_errors_test):.6f}",
            f"Std relative L2 error: {np.std(relative_errors_test):.6f}",
            f"Min relative L2 error: {np.min(relative_errors_test):.6f}",
            f"Max relative L2 error: {np.max(relative_errors_test):.6f}",
            f"on long-range VRMSE: {long_range_vrmse_test}",
        ]
        for line in lines:
            print(line)
            f.write(line + '\n')
    print(f"Statistics saved to {stats_file}")


    usage_counts = test_vqgan.analyze_codebook_usage(embedding_indices, codebook_size=codebook_size,
                                                     inference_dir=inference_dir, mode='train')
    usage_counts_test = test_vqgan.analyze_codebook_usage(embedding_indices_test, codebook_size=codebook_size,
                                                          inference_dir=inference_dir, mode='test')



    mat_data_dir = os.path.join(inference_dir, "error_embedInd_CodeUsage.mat")
    sio.savemat(mat_data_dir, {
        "relative_errors_train": relative_errors,
        "relative_errors_test": relative_errors_test,
        "embedding_indices_train": embedding_indices,
        "embedding_indices_test": embedding_indices_test,
        "all_vrmse_train": all_vrmse,
        "all_vrmse_test": all_vrmse_test,
        "long_range_vrmse_train": long_range_vrmse,
        "long_range_vrmse_test": long_range_vrmse_test,
        "codebook_usage_train": usage_counts,
        "codebook_usage_test": usage_counts_test
    })

    print(f"\nAll results saved to {mat_data_dir}")
    return mat_data_dir

def recon_visu(model, data, data_test, n_case, n_time, H, W,
                n_case_test, n_time_test, H_test, W_test, inference_dir):
    visualize_cases = [0, 2, 4, 6, 8]

    train_visualize_time = int(n_time * 3 / 4)
    print(f"\nVisualizing training data at time step: {train_visualize_time}")
    for case_idx in visualize_cases:
        if case_idx < n_case:
            test_vqgan.visualize_reconstruction(model, data, case_idx, train_visualize_time, H, W, prefix="train_", save_dir=inference_dir)


    test_visualize_time = n_time_test - 1
    print(f"\nVisualizing test data at time step: {test_visualize_time}")
    for case_idx in visualize_cases:
        if case_idx < n_case_test:
            test_vqgan.visualize_reconstruction(model, data_test, case_idx, test_visualize_time, H_test, W_test, prefix="test_", save_dir=inference_dir)

if __name__ == "__main__":
    config = load_config('configs/vqgan.yaml')
    log_dir = './outputs/vqgan/vqgan/'

    plot_loss_curves(log_dir)

    infer_model(config, log_dir=log_dir, pth_file='model_epoch_xxx.pth')
