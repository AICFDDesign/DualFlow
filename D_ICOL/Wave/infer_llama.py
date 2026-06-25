"""
main training script for inference of llama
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
from model.llama import Llama
from model.VQGAN import VQGAN
from model.model_io import load_model
from dataset.dataset_llama import load_config, load_data
from model.test_llama import  ResultsManager,  TemporalDatasetWithContext, get_test_metrics_2d_withContext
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
    print("Loading model...")
    model = Llama(config['model']).to(device)

    hidden_dim, codebook_size, codebook_dim = test.get_model_config(log_dir_vqgan)

    # Initialize model
    print("Loading model...")
    vqgan = VQGAN(hidden_dim=hidden_dim, codebook_size=codebook_size, code_dim=codebook_dim).to(device)


    ckpt_dir = os.path.join(log_dir, 'checkpoints')
    load_model(model, os.path.join(ckpt_dir, pth_file), device)
    ckpt_dir_vqgan = os.path.join(log_dir_vqgan, 'checkpoints')
    load_model(vqgan, os.path.join(ckpt_dir_vqgan, pth_dir_vqgan), device)
    model.eval()
    vqgan.eval()
    # Inference
    print("Starting infer...")
    print(f"Inference results will be saved to {inference_dir}")


    u_test, n_cases, n_time, H, W = load_data(config['infer']['ood_data_path'])
    token_test = np.load(config['ood']['ood_data_path'])


    testset = TemporalDatasetWithContext(u_test, token_test, 
                              slice_size=config['infer']['t_slice_size'], 
                              num_context_images=config['infer']['num_context_trajectories'],
                              sub_t=config['infer']['sub_t'])

    val_loader = DataLoader(
        dataset=testset, 
        batch_size=40, 
        shuffle=False, 
        num_workers=4, 
        pin_memory=True, 
    )

    results_manager = ResultsManager(base_dir=inference_dir)

    # Run test with different configurations
    test_configs = [
        
        {"input_size": 1, "num_examples": 1, "name": "wave_ood_one_shot"},
    ]
    
    all_results = []
    
    for cfg in test_configs:
        print(f"\nRunning {cfg['name']} test...")
        start_time = time()
        print(config_vqgan['job_name'] ,config['job_name'])

        l2_loss, predictions, ground_truth, context, loss_array = get_test_metrics_2d_withContext(
            val_loader, 
            model, 
            vqgan,
            t_size=config['infer']['t_slice_size'],
            input_size=cfg["input_size"],
            num_examples=cfg["num_examples"],
            token_offset=1024
        )
        dataset_name = config_vqgan['job_name'] + '_' + config['job_name']
        result = {
            "dataset": dataset_name,
            "experiment": cfg["name"],
            "input_size": cfg["input_size"],
            "num_examples": cfg["num_examples"],
            "l2_loss(%)Avg.": l2_loss * 100,
            "time": time() - start_time,
            "loss_steps": loss_array
        }
        
        all_results.append(result)
        print(f"L2 Loss(%): {l2_loss * 100:.2f}(%), Time: {result['time']:.2f}s")

        # Save results
        # results_manager.save_predictions(
        #     predictions, ground_truth, context, 
        #     dataset_name, cfg["name"]
        # )
    
    # Save metrics summary
    metrics_file = results_manager.save_metrics(all_results, dataset_name, 
                                                f"slicet{config['infer']['t_slice_size']}_input_{cfg['input_size']}_exam_{cfg['num_examples']}_test_summary")
    print(f"\nResults saved to: {metrics_file}")

    plot_file = results_manager.save_plotWithContext(predictions, ground_truth, context, cfg["num_examples"], dataset_name, 
                                          f"slicet{config['infer']['t_slice_size']}_input_{cfg['input_size']}_exam_{cfg['num_examples']}_plot",
                                            config, cfg, loss_array)
    print(f"Plot saved to: {plot_file}")

    # Print summary
    print("\n=== SUMMARY ===")
    for result in all_results:
        print(f"{result['experiment']}: L2 Loss = {result['l2_loss(%)Avg.']:.2f}(%), Time = {result['time']:.2f}s")



if __name__ == "__main__":
    seed_everything(42)
    config = load_config('configs/llama.yaml')
    log_dir = './outputs/llama/llamaCombine/'

    log_dir_vqgan = './outputs/vqgan/vqgan_L2_code1024/'
    with open('configs/vqgan.yaml', 'r') as file:
        config_vqgan = yaml.safe_load(file)

    plot_loss_llama(log_dir)

    infer_model(config, log_dir=log_dir, pth_file='model_epoch_xx.pth',
                 config_vqgan=config_vqgan, log_dir_vqgan=log_dir_vqgan, pth_dir_vqgan='model_epoch_xxx.pth')
