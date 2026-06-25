"""
main inference script for ViT
@wangliang
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "4"
import torch
from torch.utils.data import DataLoader
import numpy as np
import yaml
import random
from src.plot_loss import plot_loss_llama
from model.vit_spatiotemporal import SpatioTemporalViT
from model.VQGAN import VQGAN
from model.model_io import load_model
from dataset.dataset_vit import load_config, load_data, load_data_only_clip
from dataset.dataset_vqgan import MHDDatasetProcess
from model.test_vit import  ResultsManager, TemporalDatasetRandom, get_test_metrics_3d
from time import time
import model.test_vqgan as test

def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def infer_model(config, log_dir, pth_file, config_vqgan, log_dir_vqgan, pth_dir_vqgan):
    inference_dir = os.path.join(log_dir, 'inference')
    os.makedirs(inference_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Initialize model
    print("Loading ViT model...")
    model = SpatioTemporalViT(config['model']).to(device)

    hidden_dim, codebook_size, codebook_dim = test.get_model_config(log_dir_vqgan)

    # Initialize VQGAN
    print("Loading VQGAN model...")
    vqgan = VQGAN(7,hidden_dim=hidden_dim, codebook_size=codebook_size, code_dim=codebook_dim).to(device)


    ckpt_dir = os.path.join(log_dir, 'checkpoints')
    load_model(model, os.path.join(ckpt_dir, pth_file), device)
    ckpt_dir_vqgan = os.path.join(log_dir_vqgan, 'checkpoints')
    load_model(vqgan, os.path.join(ckpt_dir_vqgan, pth_dir_vqgan), device)
    model.eval()
    vqgan.eval()
    # Inference
    data_process  = MHDDatasetProcess(config_vqgan)
    print("Starting infer...")
    print(f"Inference results will be saved to {inference_dir}")


    u_test, n_cases, n_time, states, D, H, W = load_data_only_clip(config['infer']['test_data_path'], config['infer']['mean_stds_path'])
    token_test = np.load(config['infer']['test_token_path'])


    testset = TemporalDatasetRandom(u_test, token_test,
                              slice_size=config['infer']['t_slice_size'],
                              sub_t=config['infer']['sub_t'],
                              )


    val_loader = DataLoader(
        dataset=testset, 
        batch_size=1, 
        shuffle=False, 
        num_workers=4, 
        pin_memory=True, 
    )
    results_manager = ResultsManager(base_dir=inference_dir)

    # Run test with different configurations
    # {"input_size": 4, "num_examples": 0, "name": "slice5", "evaluate": [1,2]}
    # {"input_size": 4, "num_examples": 0, "name": "slice12", "evaluate": [2,8]}
    # {"input_size": 4, "num_examples": 0, "name": "slice30", "evaluate": [9,26]}
    test_configs = [
        {"input_size": 4, "num_examples": 0, "name": "slice30", "evaluate": [9,26]}
    ]
    
    all_results = []
    
    for cfg in test_configs:
        print(f"\nRunning {cfg['name']} test...")
        start_time = time()
        print(config_vqgan['job_name'] ,config['job_name'])

        l2_loss, predictions, ground_truth, loss_array, vrmse_array, avg_vrmse = get_test_metrics_3d(
            val_loader,
            model,
            vqgan,
            t_size=config['infer']['t_slice_size'],
            input_size=cfg["input_size"],
            data_process=data_process,
            token_offset=0,
            evaluate=cfg["evaluate"]
        )

        dataset_name = config_vqgan['job_name'] + '_' + config['job_name']
        result = {
            "dataset": dataset_name,
            "experiment": cfg["name"],
            "input_size": cfg["input_size"],
            "num_examples": cfg["num_examples"],
            "vrmse(Avg.)": avg_vrmse,
            "l2_loss(%)Avg.": l2_loss * 100,
            "time": time() - start_time,
            "loss_steps": loss_array,
            "vrmse_steps": vrmse_array,
            "evaluate": cfg["evaluate"]
        }
        
        all_results.append(result)
        print(f", VRMSE(Avg.): {avg_vrmse:.2f}, L2 Loss(%): {l2_loss * 100:.2f}(%), Time: {result['time']:.2f}s")

        # Save results
        # results_manager.save_predictions(
        #     predictions, ground_truth,
        #     dataset_name=dataset_name, experiment_name=cfg["name"]
        # )
    
    # Save metrics summary
    metrics_file = results_manager.save_metrics(all_results, dataset_name, 
                                                f"slicet{config['infer']['t_slice_size']}_input_{cfg['input_size']}_exam_{cfg['num_examples']}_test_summary")
    print(f"\nResults saved to: {metrics_file}")

    plot_file = results_manager.save_plot(predictions, ground_truth, dataset_name,
                                          f"slicet{config['infer']['t_slice_size']}_input_{cfg['input_size']}_exam_{cfg['num_examples']}_plot",
                                            config, cfg, loss_array)

    print(f"Plot saved to: {plot_file}")

    # Print summary
    print("\n=== SUMMARY ===")
    for result in all_results:
        print(f"{result['experiment']}: VRMSE = {result['vrmse(Avg.)']:.6f}, L2 Loss = {result['l2_loss(%)Avg.']:.2f}(%), Time = {result['time']:.2f}s")



if __name__ == "__main__":
    seed_everything(42)
    config = load_config('configs/vit.yaml')
    log_dir = './outputs/vit/vit/'  # Set this to your trained model directory

    log_dir_vqgan = './outputs/vqgan/vqgan_3D/'
    with open('configs/vqgan.yaml', 'r') as file:
        config_vqgan = yaml.safe_load(file)

    plot_loss_llama(log_dir)

    infer_model(config, log_dir=log_dir, pth_file='model_epoch_xx.pth',  # Set this to the checkpoint epoch to evaluate
                 config_vqgan=config_vqgan, log_dir_vqgan=log_dir_vqgan, pth_dir_vqgan='model_epoch_xx.pth')

