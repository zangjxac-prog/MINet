import torch
import torch.nn as nn
from torch.optim import Adam, SGD, AdamW
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR, ReduceLROnPlateau
import numpy as np

def get_optimizer(params, optimizer_name: str = "adam", lr: float = 0.001, **kwargs):
    """Get optimizer based on name"""
    if optimizer_name.lower() == "adam":
        return Adam(params, lr=lr, **kwargs)
    elif optimizer_name.lower() == "sgd":
        return SGD(params, lr=lr, **kwargs)
    elif optimizer_name.lower() == "adamw":
        return AdamW(params, lr=lr, **kwargs)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

def get_scheduler(optimizer, scheduler_name: str = "step", **kwargs):
    """Get learning rate scheduler based on name"""
    if scheduler_name.lower() == "step":
        return StepLR(optimizer, step_size=kwargs.get("step_size", 10), gamma=kwargs.get("gamma", 0.1))
    elif scheduler_name.lower() == "cosine":
        return CosineAnnealingLR(optimizer, T_max=kwargs.get("T_max", 50), eta_min=kwargs.get("eta_min", 0))
    elif scheduler_name.lower() == "plateau":
        return ReduceLROnPlateau(optimizer, mode="min", factor=kwargs.get("factor", 0.5), patience=kwargs.get("patience", 5))
    else:
        raise ValueError(f"Unknown scheduler: {scheduler_name}")

def count_parameters(model: nn.Module):
    """Count number of trainable parameters in model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def save_checkpoint(model, optimizer, epoch, loss, checkpoint_path):
    """Save model checkpoint"""
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "loss": loss,
    }, checkpoint_path)

def load_checkpoint(model, optimizer, checkpoint_path):
    """Load model checkpoint"""
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint["epoch"], checkpoint["loss"]

def set_random_seed(seed: int):
    """Set random seeds for reproducibility"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
