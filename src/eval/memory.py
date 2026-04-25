"""Model memory footprint utilities."""
import os
import torch


def peak_vram_mb() -> float:
    """Return peak CUDA memory allocated in MB since last reset."""
    return torch.cuda.max_memory_allocated() / 1024 ** 2


def reset_peak_vram():
    torch.cuda.reset_peak_memory_stats()


def model_disk_mb(model_dir: str) -> float:
    """Sum size of all files in a saved model directory, in MB."""
    total = 0
    for root, _, files in os.walk(model_dir):
        for f in files:
            total += os.path.getsize(os.path.join(root, f))
    return total / 1024 ** 2


def model_param_mb(model) -> float:
    """Total parameter bytes divided to MB (approximate in-memory size)."""
    total = sum(p.numel() * p.element_size() for p in model.parameters())
    return total / 1024 ** 2
