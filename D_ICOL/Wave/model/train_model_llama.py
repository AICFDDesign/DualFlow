import torch
import os

def train_model(model, train_loader, optimizer, device, epoch, rank=0):
    """
    Train model for Llama
    """
    model.train()
    avg_loss = 0.0
    samples = 0

    # Enable mixed precision training for better performance
    scaler = torch.cuda.amp.GradScaler()
    for sequences, context_sequences in train_loader:
        sequences, context_sequences = sequences.to(device), context_sequences.to(device)
        optimizer.zero_grad()
        b = sequences.shape[0]
        samples += b
        # Use autocast for forward pass
        with torch.cuda.amp.autocast():
            outputs = model.forward(sequences, context_sequences)
            loss = outputs['loss']

        # Scale loss and backward pass
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        # Print every 50 steps to reduce synchronization overhead
        # if rank == 0 and (i + 1) % 50 == 0:
        #     print(f"Training step {i+1}/{len(train_loader)}: Loss: {loss.item():.6f}")

        avg_loss += (b*loss).item()
    
    avg_loss /= samples
    if rank == 0:
        print(f"[Epoch {epoch}] Train Loss: {avg_loss:.6f}")

def test_model(model, test_loader, device, epoch, rank=0):
    """
    Test model for Llama
    """
    model.eval()
    avg_loss = 0.0
    samples = 0

    with torch.no_grad():
        for sequences, context_sequences in test_loader:
            sequences, context_sequences = sequences.to(device), context_sequences.to(device)
            b = sequences.shape[0]
            samples += b
            outputs = model.forward(sequences, context_sequences)
            loss = b*outputs['loss']
            avg_loss += loss.item()

    avg_loss /= samples
    if rank == 0:
        print(f"[Epoch {epoch}] Test Loss: {avg_loss:.6f}")

def save_model(model, ckpt_dir, epoch, cfg, rank=0):
    """
    Save model checkpoint.
    Handles DDP wrapper automatically.
    """
    save_name = f"model_epoch_{epoch}.pth"
    path = os.path.join(ckpt_dir, save_name)
    
    # Extract model from DDP wrapper if necessary
    model_state = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
    
    to_save = {
        'model': model_state,
        'epoch': epoch,
        'cfg': cfg,
    }

    torch.save(to_save, path)
    if rank == 0:
        print(f"Model saved to {path}")
def load_model(model, ckpt_path, device, rank=0):
    """
    Load model checkpoint.
    Handles DDP wrapper automatically.
    """
    checkpoint = torch.load(ckpt_path, map_location=device)
    
    # Load state dict, handling DDP wrapper
    if hasattr(model, 'module'):
        model.module.load_state_dict(checkpoint['model'])
    else:
        model.load_state_dict(checkpoint['model'])
    
    # start_epoch = checkpoint.get('epoch', 0)
    if rank == 0:
        print(f"Model loaded from {ckpt_path}")
    return