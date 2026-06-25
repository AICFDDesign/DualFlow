""""
main training script for 3D VQGAN MHD
@wangliang
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"  # Specify which GPUs to use "0,1,2,3"
import warnings
import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import time
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import yaml
import gc
import random

from dataset.dataset_vqgan import create_dataloader
from STF_BCViT.MHD.model.VQGAN import VQGAN, adopt_weight, calculate_adaptive_weight, RelativeL2
from model.model_io import save_model, load_model, load_pretrained_partial_weights
from model.Discriminator import UNetDiscriminatorSN
from model.PerceptualLoss import PerceptualLoss3D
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
    os.environ['MASTER_PORT'] = '12377'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

    # Suppress DDP gradient stride mismatch warning (safe to ignore for 1x1x1 convs)
    warnings.filterwarnings('ignore', message='Grad strides do not match bucket view strides')

def cleanup_ddp():
    """Clean up the distributed environment."""
    dist.destroy_process_group()

def random_seed(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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
    train_loader = create_dataloader(config, mode='train', rank=rank, world_size=world_size,
                                     random_crop=True, crop_size=config['train'].get('crop_size', None))
    valid_loader = create_dataloader(config, mode='valid', rank=rank, world_size=world_size,
                                     random_crop=True, crop_size=config['valid'].get('crop_size', None))

    # Synchronize after train data loading
    dist.barrier(device_ids=[rank])

    if rank == 0:
        print("Dataset loaded successfully.")

    # Initialize model
    img_channels = config.get('img_channels', 7)
    dropout_rate = config['model']['dropout_rate']
    if rank == 0:
        print("Initializing model...")
        print(f"Dropout rate set to {dropout_rate}.")
        print(f"Image channels: {img_channels}")
    hidden_dim = config['gan']['hidden_dim']
    codebook_size = config['codebook']['codebook_size']
    codebook_dim = config['codebook']['codebook_dim']
    model_vqgan = VQGAN(img_channels, hidden_dim=hidden_dim, codebook_size=codebook_size, code_dim=codebook_dim, dropout=dropout_rate).to(device)
    model_discriminator = UNetDiscriminatorSN(num_in_ch=img_channels).to(device)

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
            load_pretrained_partial_weights(model_vqgan, config['train']['vqgan_pretrained_path'], device, rank)
            # load_pretrained_partial_weights(model_discriminator, config['train']['disc_pretrained_path'], device, rank)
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
        find_unused_parameters=True,
    )
    model_discriminator = DDP(
        model_discriminator,
        device_ids=[rank],
        broadcast_buffers=False,
    )

    # Define loss function and optimizer
    samples_per_gpu = len(list(train_loader.sampler))
    samples_per_gpu_valid = len(list(valid_loader.sampler))


    lr = config['opt']['lr']

    if rank == 0:
        print("train set")
        print(f'Batches per epoch: {len(train_loader)}')
        print(f'Samples per GPU: {samples_per_gpu}')
        print("valid set")
        print(f'Batches per epoch: {len(valid_loader)}')
        print(f'Samples per GPU: {samples_per_gpu_valid}')
        print("Starting training...")
    train_start_time = time.time()
    start_epoch = 0

    opt_vq = optim.Adam(model_vqgan.parameters(), lr=lr, betas=(0.5, 0.9))
    opt_disc = optim.Adam(model_discriminator.parameters(), lr=lr , betas=(0.5, 0.9))
    scheduler_vq = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_vq,
            T_max=config['train']['num_epochs'],
            eta_min=1e-7
        )
    scheduler_disc = optim.lr_scheduler.CosineAnnealingLR(
            opt_disc,
            T_max=config['train']['num_epochs'],
            eta_min=1e-7
        )
    rec_loss_fn = RelativeL2() if config['train']['recLossFn_use_rell2'] else nn.L1Loss()


    use_perceptual_loss = config['train'].get('use_perceptual_loss', False)
    perceptual_weight = config['train'].get('perceptual_weight', 1.0)
    criterion_GAN = torch.nn.BCEWithLogitsLoss()
    if use_perceptual_loss:
        perceptual_loss_fn = PerceptualLoss3D(weight_path='./pretrained/resnet_10_23dataset.pth', device=device).to(device)
        if rank == 0:
            print(f"Perceptual loss enabled with weight: {perceptual_weight}")
    else:
        perceptual_loss_fn = None
        if rank == 0:
            print("Perceptual loss disabled")

    for epoch in range(start_epoch, config['train']['num_epochs']):
        if rank == 0:
            epoch_start_time = time.time()
            print(f'[Epoch {epoch + 1}/{config["train"]["num_epochs"]}]')

        # Set epoch for distributed sampler
        train_loader.sampler.set_epoch(epoch)

        model_vqgan.train()
        model_discriminator.train()
        disc_weight = adopt_weight(config['train']['d_weight'],
                                   epoch, config['train']['disc_start_epoch'])
        disc_active = epoch >= config['train']['disc_start_epoch'] - 1


        if hasattr(model_vqgan.module, 'quantizer'):
            model_vqgan.module.quantizer.reset_usage_count()

        epoch_loss_vq = 0.0
        epoch_loss_recon = 0.0
        epoch_loss_embedding = 0.0
        epoch_loss_gan = 0.0
        epoch_loss_disc = 0.0
        epoch_loss_perceptual = 0.0

        for i, imgs in enumerate(train_loader):

            imgs = imgs.to(device)
            b, c, d, h, w = imgs.shape
            batch_size = imgs.size(0)

            valid = torch.ones((b, 1, d, h, w), requires_grad=False).to(device)
            fake = torch.zeros((b, 1, d, h, w), requires_grad=False).to(device)


            opt_vq.zero_grad()


            x_recon, embedding_loss = model_vqgan(imgs)


            recon_loss = rec_loss_fn(x_recon, imgs)


            if use_perceptual_loss and perceptual_loss_fn is not None:
                perceptual_loss = perceptual_loss_fn(x_recon, imgs)
                total_recon_loss = recon_loss + perceptual_weight * perceptual_loss
            else:
                perceptual_loss = torch.tensor(0.0, device=device)
                total_recon_loss = recon_loss


            if disc_active:
                pred_real = model_discriminator(imgs).detach()
                pred_fake = model_discriminator(x_recon)
                g_loss = (
                    criterion_GAN(pred_fake - pred_real.mean(0, keepdim=True), valid) +
                    criterion_GAN(pred_real - pred_fake.mean(0, keepdim=True), fake)
                ) / 2
            else:
                g_loss = torch.tensor(0.0, device=device)
            loss_vq = total_recon_loss + embedding_loss + disc_weight*g_loss

            loss_vq.backward()
            opt_vq.step()


            if disc_active:
                opt_disc.zero_grad()


                pred_real = model_discriminator(imgs)
                pred_fake = model_discriminator(x_recon.detach())

                loss_real = criterion_GAN(pred_real - pred_fake.mean(0, keepdim=True), valid)
                loss_fake = criterion_GAN(pred_fake - pred_real.mean(0, keepdim=True), fake)

                d_loss = (loss_real + loss_fake) / 2

                d_loss.backward()
                opt_disc.step()
            else:
                d_loss = torch.tensor(0.0, device=device)

            epoch_loss_vq += loss_vq * batch_size
            epoch_loss_recon += recon_loss * batch_size
            epoch_loss_embedding += embedding_loss * batch_size
            epoch_loss_gan += g_loss * batch_size
            epoch_loss_disc += d_loss * batch_size
            if use_perceptual_loss:
                epoch_loss_perceptual += perceptual_loss * batch_size
        scheduler_vq.step()
        if disc_active:
            scheduler_disc.step()

        epoch_loss_vq /= samples_per_gpu
        epoch_loss_recon /= samples_per_gpu
        epoch_loss_embedding /= samples_per_gpu
        epoch_loss_gan /= samples_per_gpu
        epoch_loss_disc /= samples_per_gpu
        if use_perceptual_loss:
            epoch_loss_perceptual /= samples_per_gpu

        if rank == 0:
            epoch_time = time.time() - epoch_start_time
            log_msg = (f"Epoch {epoch + 1} train Losses: VQGAN: {epoch_loss_vq:.6f}, "
                      f"Recon: {epoch_loss_recon:.6f}, "
                      f"Embedding: {epoch_loss_embedding:.6f}, D_Weight: {disc_weight:.2f}, "
                      f"GAN: {epoch_loss_gan:.6f}, Disc: {epoch_loss_disc:.4f}")
            if use_perceptual_loss:
                log_msg += f", Perceptual: {epoch_loss_perceptual:.6f}"
            print(log_msg)
            print(f"Epoch {epoch + 1} training time: {epoch_time:.6f}s, LR: {scheduler_vq.get_last_lr()[0]:.6f}")


            if hasattr(model_vqgan.module, 'quantizer'):
                util, active = model_vqgan.module.quantizer.get_codebook_utilization()
                print(f"Codebook utilization: {util:.2%} ({active}/{model_vqgan.module.quantizer.num_embeddings} active)")

        # Only save on rank 0
        if config['train']['save_interval']:
            if (epoch + 1) % config['train']['save_interval'] == 0 and rank == 0:
                save_model(model_vqgan, ckpt_dir, epoch+1, config)
        if (epoch + 1) % config['valid']['interval'] == 0:
            model_vqgan.eval()
            model_discriminator.eval()
            epoch_loss_vq_test = 0.0
            epoch_loss_recon_test = 0.0
            epoch_loss_embedding_test = 0.0
            epoch_loss_gan_test = 0.0
            with torch.no_grad():
                for i, imgs in enumerate(valid_loader):
                    imgs = imgs.to(device)
                    b, c, d, h, w = imgs.shape

                    batch_size = imgs.shape[0]
                    x_recon, embedding_loss = model_vqgan(imgs)

                    recon_loss = rec_loss_fn(x_recon, imgs)

                    if disc_active:
                        valid = torch.ones((b, 1, d, h, w), requires_grad=False).to(device)
                        fake = torch.zeros((b, 1, d, h, w), requires_grad=False).to(device)
                        pred_real = model_discriminator(imgs)
                        pred_fake = model_discriminator(x_recon)
                        g_loss = (
                            criterion_GAN(pred_fake - pred_real.mean(0, keepdim=True), valid) +
                            criterion_GAN(pred_real - pred_fake.mean(0, keepdim=True), fake)
                        ) / 2
                    else:
                        g_loss = torch.tensor(0.0, device=device)
                    loss_vq = recon_loss + embedding_loss

                    # d_loss = (loss_real + loss_fake) / 2

                    epoch_loss_vq_test += loss_vq * batch_size
                    epoch_loss_recon_test += recon_loss * batch_size
                    epoch_loss_embedding_test += embedding_loss * batch_size
                    epoch_loss_gan_test += g_loss * batch_size

            epoch_loss_vq_test /= samples_per_gpu_valid
            epoch_loss_recon_test /= samples_per_gpu_valid
            epoch_loss_embedding_test /= samples_per_gpu_valid
            epoch_loss_gan_test /= samples_per_gpu_valid
            if rank == 0:
                print(f"Epoch {epoch + 1} valid Losses: VQGAN: {epoch_loss_vq_test:.4f}, "
                      f"Recon: {epoch_loss_recon_test:.4f}, "
                      f"Embedding: {epoch_loss_embedding_test:.4f}, "
                      f"GAN: {epoch_loss_gan_test:.4f}")

        gc.collect()
        torch.cuda.empty_cache()

    if rank == 0:
        save_model(model_vqgan, ckpt_dir, epoch+1, config)
        save_model(model_discriminator, ckpt_dir, epoch+1, config, is_Disc=True)
        print(f"Training time: {(time.time() - train_start_time):.4f}s")
        print("Training completed.")

    cleanup_ddp()



if __name__ == "__main__":
    print("="*20+"VQGAN 3D Training"+ "="*20)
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
