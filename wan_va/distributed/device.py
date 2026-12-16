# Device helpers so the trainer runs on any torch accelerator (CUDA, TPU, CPU).
# On CUDA every helper reduces to the call upstream made directly.
import os

import torch
import torch.distributed as dist


def device_type():
    """LBVA_DEVICE overrides; else the current torch accelerator; else cpu."""
    env = os.environ.get("LBVA_DEVICE")
    if env:
        return env
    acc = torch.accelerator.current_accelerator()
    return acc.type if acc is not None else "cpu"


def _local_index(local_rank):
    # torch_tpu in distributed mode exposes only the rank's own TensorCore, at index 0.
    if device_type() == "tpu" and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        return 0
    return local_rank


def get_device(local_rank):
    dt = device_type()
    if dt == "cpu":
        return torch.device("cpu")
    return torch.device(dt, _local_index(local_rank))


def set_device(local_rank):
    if device_type() != "cpu":
        torch.accelerator.set_device_index(_local_index(local_rank))


def dist_backend():
    """LBVA_DIST_BACKEND overrides; else torch's default for the device (nccl on cuda)."""
    env = os.environ.get("LBVA_DIST_BACKEND")
    if env:
        return env
    return dist.get_default_backend_for_device(device_type())


def synchronize():
    if device_type() != "cpu" and torch.accelerator.is_available():
        torch.accelerator.synchronize()


def empty_cache():
    if device_type() != "cpu" and torch.accelerator.is_available():
        torch.accelerator.empty_cache()


def max_memory_allocated_gib():
    if device_type() == "cpu" or not torch.accelerator.is_available():
        return None
    try:
        return torch.accelerator.max_memory_allocated() / 2**30
    except (RuntimeError, NotImplementedError):
        return None


def reset_peak_memory_stats():
    if device_type() == "cpu" or not torch.accelerator.is_available():
        return
    try:
        torch.accelerator.reset_peak_memory_stats()
    except (RuntimeError, NotImplementedError):
        pass
