""""
main training script for VQGAN - flapping
@wangliang
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"  # Specify which GPUs to use
import torch
import torch.optim as optim
import torch.nn as nn
from model.lpips import LPIPS
import torch.nn.functional as F
import numpy as np
import time
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import yaml
import gc

from dataset.dataset_vqgan import create_dataloader
from model.VQGAN import VQGAN, adopt_weight, calculate_adaptive_weight, RelativeL2
from model.model_io import save_model, load_model, load_pretrained_partial_weights
from model.Discriminator import NLayerDiscriminator, weights_init
from src.logger import setup_logger, setup_ddp_child_logger


def load_config(config_path):
    print(f"Loading configuration from {config_path}")
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    print(f"Configuration loaded successfully.")
    return config

def setup_ddp(rank, world_size):
    """Initialize the distributed environment."""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

def cleanup_ddp():
    """Clean up the distributed environment."""
    dist.destroy_process_group()

def random_seed(seed=255):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

def run_model(rank, world_size, config, log_dir, ckpt_dir):
    # Setup DDP
    setup_ddp(rank, world_size)
    device = torch.device(f'cuda:{rank}')

    # Setup logging for this child process (only rank 0)
    if rank == 0:
        setup_ddp_child_logger(log_dir, rank)
        print(f'Using {world_size} GPUs for training')
        print(f'Batch size per GPU: {config["train"]["batch_size"]}')
        print(f'Effective global batch size: {config["train"]["batch_size"] * world_size}')

    # Load dataset with DDP support
    if rank == 0:
        print("Making dataset...")

    # Create train dataloader (each process loads independently but efficiently)
    train_loader = create_dataloader(config, mode='train', rank=rank, world_size=world_size)
    test_loader = create_dataloader(config, mode='test', rank=rank, world_size=world_size)

    # Synchronize after train data loading
    dist.barrier()

    if rank == 0:
        print("Dataset loaded successfully.")

    # Initialize model
    dropout_rate=config['model']['dropout_rate']
    if rank == 0:
        print("Initializing model...")
        print(f"Dropout rate set to {dropout_rate}.")
    hidden_dim = config['gan']['hidden_dim']
    codebook_size = config['codebook']['codebook_size']
    codebook_dim = config['codebook']['codebook_dim']
    model_vqgan = VQGAN(hidden_dim=hidden_dim, codebook_size=codebook_size, code_dim=codebook_dim,dropout=dropout_rate).to(device)
    model_discriminator = NLayerDiscriminator(in_channels=1).to(device).apply(weights_init)

    perceptual_loss = LPIPS(rank).eval().to(device)

    if rank == 0:
        para_count_gan = sum(p.numel() for p in model_vqgan.parameters() if p.requires_grad)
        para_count_discriminator = sum(p.numel() for p in model_discriminator.parameters() if p.requires_grad)
        print("Model initialized successfully.")
        print(f'Total trainable parameters (GAN): {para_count_gan}')
        print(f'Total trainable parameters (Discriminator): {para_count_discriminator}')

    if config['train']['ckpt_path']:
        if rank == 0:
            print(f"Loading model from checkpoint: {config['train']['ckpt_path']} !!!")
        start_epoch = load_model(model_vqgan, config['train']['ckpt_path'], device, rank)
    elif config['train']['vqgan_pretrained_path']:
        if rank == 0:
            print(f"Loading pretrained model from: {config['train']['vqgan_pretrained_path']} !!!")
            # load_pretrained_model(model_vqgan, config['train']['pretrained_path'], device, rank)
            load_pretrained_partial_weights(model_vqgan, config['train']['vqgan_pretrained_path'], device, rank)
            load_pretrained_partial_weights(model_discriminator, config['train']['disc_pretrained_path'], device, rank)
        if rank == 0:
            para_count = sum(p.numel() for p in model_vqgan.parameters() if p.requires_grad)
            print(f'VQGAN trainable parameters becomes: {para_count}')
    else:
        if rank == 0:
            print("No checkpoint path and pretrained model provided.")

    dist.barrier()

    model_vqgan = DDP(
        model_vqgan,
        device_ids=[rank],
        broadcast_buffers=False,
    )
    model_discriminator = DDP(
        model_discriminator,
        device_ids=[rank],
        broadcast_buffers=False,
    )

    # Define loss function and optimizer
    samples_per_gpu = len(list(train_loader.sampler))
    samples_per_gpu_test = len(list(test_loader.sampler))
    if rank == 0:
        print("train set")
        print(f'Batches per epoch: {len(train_loader)}')
        print(f'Samples per GPU: {samples_per_gpu}')
        print("test set")
        print(f'Batches per epoch: {len(test_loader)}')
        print(f'Samples per GPU: {samples_per_gpu_test}')
        print("Starting training...")
    train_start_time = time.time()
    start_epoch = 0

    lr = config['opt']['lr']
    opt_vq = optim.Adam(model_vqgan.parameters(), lr=lr, betas=(0.5, 0.9))
    opt_disc = optim.Adam(model_discriminator.parameters(), lr=lr, betas=(0.5, 0.9))
    scheduler_vq = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_vq,
            T_max=config['train']['num_epochs'],
            eta_min=0
        )
    scheduler_disc = optim.lr_scheduler.CosineAnnealingLR(
            opt_disc,
            T_max=config['train']['num_epochs'],
            eta_min=0
        )
    rec_loss_fn = RelativeL2() if config['train']['recLossFn_use_rell2'] else nn.L1Loss()

    for epoch in range(start_epoch, config['train']['num_epochs']):
        if rank == 0:
            epoch_start_time = time.time()
            print(f'[Epoch {epoch + 1}/{config["train"]["num_epochs"]}]')

        # Set epoch for distributed sampler
        # if hasattr(train_loader.sampler, 'set_epoch'):
        train_loader.sampler.set_epoch(epoch)

        model_vqgan.train()
        model_discriminator.train()
        disc_weight = adopt_weight(0.8, epoch, config['train']['disc_start_epoch'])
        epoch_loss_vq = 0.0
        epoch_loss_recon = 0.0
        epoch_loss_perceptual = 0.0
        epoch_loss_embedding = 0.0
        epoch_loss_gan = 0.0
        epoch_loss_disc = 0.0
        for i, imgs in enumerate(train_loader):

            imgs = imgs.to(device)
            batch_size = imgs.size(0)


            opt_vq.zero_grad()


            x_recon, embedding_loss = model_vqgan(imgs)


            # recon_loss = torch.mean(torch.abs(imgs - x_recon))
            # Rel. L2
            recon_loss = rec_loss_fn(x_recon, imgs)


            p_loss = torch.mean(perceptual_loss(imgs, x_recon))


            disc_fake = model_discriminator(x_recon)
            g_loss = -torch.mean(disc_fake)


            lambda_gan = calculate_adaptive_weight(
                recon_loss + p_loss,
                g_loss,
                last_layer=model_vqgan.module.decoder.get_last_layer()
            )


            g_loss = disc_weight * lambda_gan * g_loss
            loss_vq = recon_loss + p_loss + embedding_loss + g_loss

            loss_vq.backward()
            opt_vq.step()


            opt_disc.zero_grad()


            disc_real = model_discriminator(imgs)
            disc_fake = model_discriminator(x_recon.detach())

            # Hinge Loss
            d_loss_real = torch.mean(torch.relu(1.0 - disc_real))
            d_loss_fake = torch.mean(torch.relu(1.0 + disc_fake))
            d_loss = disc_weight * (d_loss_real + d_loss_fake) / 2

            d_loss.backward()
            opt_disc.step()

            epoch_loss_vq += loss_vq * batch_size
            epoch_loss_recon += recon_loss * batch_size
            epoch_loss_perceptual += p_loss * batch_size
            epoch_loss_embedding += embedding_loss * batch_size
            epoch_loss_gan += g_loss * batch_size
            epoch_loss_disc += d_loss * batch_size
        scheduler_vq.step()
        scheduler_disc.step()

        epoch_loss_vq /= samples_per_gpu
        epoch_loss_recon /= samples_per_gpu
        epoch_loss_perceptual /= samples_per_gpu
        epoch_loss_embedding /= samples_per_gpu
        epoch_loss_gan /= samples_per_gpu
        epoch_loss_disc /= samples_per_gpu

        if rank == 0:
            epoch_time = time.time() - epoch_start_time
            print(f"Epoch {epoch + 1} train Losses: VQGAN: {epoch_loss_vq:.6f}, "
                  f"Recon: {epoch_loss_recon:.6f}, Perceptual: {epoch_loss_perceptual:.6f}, "
                  f"Embedding: {epoch_loss_embedding:.6f}, D_Weight: {disc_weight:.2f}, "
                  f"GAN: {epoch_loss_gan:.6f}, Disc: {epoch_loss_disc:.4f}")
            print(f"Epoch {epoch + 1} training time: {epoch_time:.6f}s, LR: {scheduler_vq.get_last_lr()[0]:.6f}")
            if epoch < 3:
                print(f"lambda_gan: {lambda_gan:.6f}")

        # Only save on rank 0
        if config['train']['save_interval']:
            if (epoch + 1) % config['train']['save_interval'] == 0 and rank == 0:
                save_model(model_vqgan, ckpt_dir, epoch+1, config)
        if (epoch + 1) % config['test']['interval'] == 0:
            model_vqgan.eval()
            model_discriminator.eval()
            epoch_loss_vq_test = 0.0
            epoch_loss_recon_test = 0.0
            epoch_loss_perceptual_test = 0.0
            epoch_loss_embedding_test = 0.0
            epoch_loss_disc_test = 0.0
            with torch.no_grad():
                for i, imgs in enumerate(test_loader):
                    imgs = imgs.to(device)
                    batch_size = imgs.shape[0]
                    x_recon, embedding_loss = model_vqgan(imgs)

                    recon_loss = rec_loss_fn(x_recon, imgs)

                    p_loss = torch.mean(perceptual_loss(imgs, x_recon))
                    disc_real = model_discriminator(imgs)
                    disc_fake = model_discriminator(x_recon)
                    loss_vq = recon_loss + p_loss + embedding_loss

                    # Hinge Loss
                    d_loss_real = torch.mean(torch.relu(1.0 - disc_real))
                    d_loss_fake = torch.mean(torch.relu(1.0 + disc_fake))
                    d_loss = disc_weight * (d_loss_real + d_loss_fake) / 2

                    epoch_loss_vq_test += loss_vq * batch_size
                    epoch_loss_recon_test += recon_loss * batch_size
                    epoch_loss_perceptual_test += p_loss * batch_size
                    epoch_loss_embedding_test += embedding_loss * batch_size
                    epoch_loss_disc_test += d_loss * batch_size

            epoch_loss_vq_test /= samples_per_gpu_test
            epoch_loss_recon_test /= samples_per_gpu_test
            epoch_loss_perceptual_test /= samples_per_gpu_test
            epoch_loss_embedding_test /= samples_per_gpu_test
            epoch_loss_disc_test /= samples_per_gpu_test
            if rank == 0:
                print(f"Epoch {epoch + 1} test Losses: VQGAN: {epoch_loss_vq_test:.4f}, "
                      f"Recon: {epoch_loss_recon_test:.4f}, Perceptual: {epoch_loss_perceptual_test:.4f}, "
                      f"Embedding: {epoch_loss_embedding_test:.4f}, "
                      f"Disc: {epoch_loss_disc_test:.4f}")

        gc.collect()
        torch.cuda.empty_cache()

    if rank == 0:
        save_model(model_vqgan, ckpt_dir, epoch+1, config)
        save_model(model_discriminator, ckpt_dir, epoch+1, config, is_Disc=True)
        print(f"Training time: {(time.time() - train_start_time):.4f}s")
        print("Training completed.")

    cleanup_ddp()



if __name__ == "__main__":
    print("="*20+"VQGAN Training"+ "="*20)
    random_seed()
    config = load_config('configs/vqgan.yaml')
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
