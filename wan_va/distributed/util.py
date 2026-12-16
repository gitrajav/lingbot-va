# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import torch
import torch.distributed as dist

from .device import dist_backend, set_device


def _configure_model(model, shard_fn, param_dtype, device, eval_mode=True):
    """
    TODO
    """
    if eval_mode:
        model.eval().requires_grad_(False)
    if dist.is_initialized():
        dist.barrier()

    if dist.is_initialized():
        model = shard_fn(model)
    else:
        model.to(param_dtype)
        model.to(device)

    return model


def init_distributed(world_size, local_rank, rank):
    # if world_size > 1:
    set_device(local_rank)
    backend = dist_backend()
    if "tpu" in backend:
        import os
        store_path = os.environ.get("LBVA_FILE_STORE")
        if store_path:
            # Single-host FileStore rendezvous (IPv6-only TPU pods; default libuv TCPStore binds IPv4).
            dist.init_process_group(backend=backend,
                                    store=dist.FileStore(store_path, world_size),
                                    rank=rank,
                                    world_size=world_size)
            return
        # Multi-host IPv6-only TPU pods: POSIX TCPStore (use_libuv=False) binds AF_INET6 cleanly.
        host_name = os.environ.get("MASTER_ADDR", "::1").strip("[]")
        store = dist.TCPStore(
            host_name=host_name,
            port=int(os.environ.get("MASTER_PORT", "29511")),
            world_size=world_size,
            is_master=(rank == 0),
            use_libuv=False,
        )
        dist.init_process_group(backend=backend,
                                store=store,
                                rank=rank,
                                world_size=world_size)
        return
    dist.init_process_group(backend=backend,
                            init_method="env://",
                            rank=rank,
                            world_size=world_size)

def dist_mean(local_tensor):
    if dist.is_initialized():
        dist.all_reduce(local_tensor, op=dist.ReduceOp.AVG)
    return local_tensor

def dist_max(local_tensor):
    if dist.is_initialized():
        dist.all_reduce(local_tensor, op=dist.ReduceOp.MAX)
    return local_tensor
