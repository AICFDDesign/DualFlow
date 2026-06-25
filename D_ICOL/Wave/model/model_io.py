import torch
import os

def save_model(model, ckpt_dir, epoch, cfg, is_Disc=False):
    """
    Save model checkpoint.
    Handles DDP wrapper automatically.
    """
    save_name = f"model_epoch_{epoch}.pth"
    if is_Disc:
        save_name = f"model_disc_epoch_{epoch}.pth"
    path = os.path.join(ckpt_dir, save_name)

    # Extract model from DDP wrapper if necessary
    model_state = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()

    to_save = {
        'model': model_state,
        'epoch': epoch,
        'cfg': cfg,
    }

    torch.save(to_save, path)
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

    start_epoch = checkpoint.get('epoch', 0)
    if rank == 0:
        print(f"Model loaded from {ckpt_path}, starting at epoch {start_epoch}")
    return start_epoch

def load_pretrained_model(model, pretrained_path, device, rank=0):
    """
    Load pretrained model checkpoint.
    Handles DDP wrapper automatically.
    """
    checkpoint = torch.load(pretrained_path, map_location=device)

    # Load state dict, handling DDP wrapper
    if hasattr(model, 'module'):
        model.module.load_state_dict(checkpoint['model'])
    else:
        model.load_state_dict(checkpoint['model'])

    if rank == 0:
        print(f"Pretrained model loaded from {pretrained_path}")

def load_pretrained_partial_weights(model, pretrained_path, device, rank=0):
    ""
    checkpoint = torch.load(pretrained_path, map_location=device)
    pretrained_state = checkpoint["model"] if "model" in checkpoint else checkpoint

    # get current (possibly DDP-wrapped) state dict
    target_is_ddp = hasattr(model, "module")
    target_state = model.module.state_dict() if target_is_ddp else model.state_dict()

    matched, skipped = 0, 0
    for k, v in pretrained_state.items():
        if k in target_state and target_state[k].shape == v.shape:
            target_state[k] = v
            matched += 1
        else:
            skipped += 1

    # load back with strict=False to allow missing/unmatched keys
    if target_is_ddp:
        model.module.load_state_dict(target_state, strict=False)
    else:
        model.load_state_dict(target_state, strict=False)

    if rank == 0:
        print(f"[partial load] matched {matched} tensors, skipped {skipped}.")
        if "epoch" in checkpoint:
            print(f"[partial load] checkpoint epoch: {checkpoint['epoch']}")

    return checkpoint.get("epoch", 0)

def load_weights_exclude_codebook(model, pretrained_path, device):
    ""
    if not os.path.exists(pretrained_path):
        print(f"Checkpoint not found: {pretrained_path}")
        return

    print(f"Loading partial weights from {pretrained_path} (Excluding Codebook)...")
    checkpoint = torch.load(pretrained_path, map_location=device)
    checkpoint = checkpoint["model"] if "model" in checkpoint else checkpoint



    new_state_dict = {}
    for k, v in checkpoint.items():


        if 'quantizer' in k:
            continue

        new_state_dict[k] = v


    missing_keys, unexpected_keys = model.load_state_dict(new_state_dict, strict=False)

    print(f"Partial weights loaded.")
    print(f"Missing keys (Expected, should be codebook only): {missing_keys} ...")
