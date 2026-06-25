import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0,1,2,3'
# ignore warning: ".*epoch parameter.*", because we use custom scheduler.
import warnings
warnings.filterwarnings('ignore', message='.*epoch parameter.*')
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import numpy as np
import time
import random
import gc
from model.llama import Llama
from src.logger import setup_logger, setup_ddp_child_logger
from dataset.dataset_llama import load_config, create_TemporalDataloaderWithContext
from src.fn import get_optimizer
from model.train_model_llama import train_model, test_model, save_model, load_model


def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False

def setup_ddp(rank, world_size):
    """Initialize the distributed environment."""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

def cleanup_ddp():
    """Clean up the distributed environment."""
    dist.destroy_process_group()

def run_model(rank, world_size, cfg, log_dir, ckpt_dir):
    # Setup DDP
    setup_ddp(rank, world_size)
    DEVICE = torch.device(f'cuda:{rank}')
    # seed_everything(42)

    # Setup logging for this child process (only rank 0)
    if rank == 0:
        setup_ddp_child_logger(log_dir, rank)
        print(f'Using {world_size} GPUs for training')
        print(f'Batch size per GPU: {cfg["train"]["batch_size"]}')
        print(f'Effective global batch size: {cfg["train"]["batch_size"] * world_size}')

    train_dataloader = create_TemporalDataloaderWithContext(cfg, mode='train', rank=rank, world_size=world_size)
    test_dataloader = create_TemporalDataloaderWithContext(cfg, mode='val', rank=rank, world_size=world_size)
    if rank == 0:
        print(f'Samples per epoch: {len(train_dataloader.dataset)}')
        print(f'Batches per epoch: {len(train_dataloader)}')
        print("Starting training...")


    model = Llama(cfg['model']).to(DEVICE)
    model = DDP(model, device_ids=[rank], broadcast_buffers=False)
    para_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if rank==0:
        print(f"paras of model: {para_count}")

    if cfg['train']['pretrained_path']:
        load_model(model, cfg['train']['pretrained_path'], DEVICE, rank)
        if rank==0:
            print(f"Loaded pretrained model from {cfg['train']['pretrained_path']}")
    else:
        if rank==0:
            print(f"No pretrained model found, starting from scratch.")

    optimizer, opt_scheduler = get_optimizer(model, cfg)


    start_epoch = 0
    time_used = 0
    for epoch in range(start_epoch, cfg['train']['num_epochs']):
        train_dataloader.sampler.set_epoch(epoch)
        time_start = time.time()
        train_model(model, train_dataloader, optimizer, DEVICE, epoch+1, rank)
        time_per_epoch = time.time() - time_start
        time_used += time_per_epoch
        if rank==0:
            print(f"[Epoch {epoch+1}] Time: {time_per_epoch:.2f} s")

        opt_scheduler.step()

        if cfg['train']['save_interval']:
            if (epoch + 1) % cfg['train']['save_interval'] == 0 and rank==0:
                save_model(model, ckpt_dir, epoch+1, cfg)
        if (epoch + 1) % cfg['test']['interval'] == 0:
            test_model(model, test_dataloader, DEVICE, epoch+1, rank)

        gc.collect()
        torch.cuda.empty_cache()
    if rank==0:
        save_model(model, ckpt_dir, epoch+1, cfg)
        print("Training complete, models saved!")
        print(f"Total training time: {time_used:.2f} s")

    cleanup_ddp()
if __name__ == "__main__":
    print("="*20+"Transformer Training"+ "="*20)
    config = load_config('configs/llama.yaml')
    os.makedirs(config['logging']['dir'], exist_ok=True)
    logger, log_dir, ckpt_dir = setup_logger(base_folder=config['logging']['dir'], jobname=config['job_name'])

    print(config)

    # Get number of available GPUs
    world_size = torch.cuda.device_count()
    if world_size < 2:
        print(f"Warning: Only {world_size} GPU(s) available. Multi-GPU training requires at least 2 GPUs.")
        print("Running on single GPU...")
        world_size = 1

    # Launch multi-process training
    torch.multiprocessing.spawn(
        run_model,
        args=(world_size, config, log_dir, ckpt_dir),
        nprocs=world_size,
        join=True
    )
