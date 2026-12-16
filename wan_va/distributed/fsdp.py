# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import gc

import torch
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy

from .device import device_type, empty_cache

from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper as ptd_checkpoint_wrapper,
)

def apply_ac(model):
    """Apply activation checkpointing to the model."""
    is_tpu = device_type() == "tpu"
    for layer_id, transformer_block in enumerate(model.blocks):
        if is_tpu:
            import os
            if layer_id == 0:
                torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 32)
                torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 32)
                if hasattr(torch._dynamo.config, "accumulated_recompile_limit"):
                    torch._dynamo.config.accumulated_recompile_limit = max(
                        torch._dynamo.config.accumulated_recompile_limit, 1024
                    )
            compile_mode = os.environ.get("LBVA_TPU_COMPILE", "inside_ac")
            ac_mode = os.environ.get("LBVA_TPU_AC_MODE", "adaptive")
            if ac_mode == "adaptive":
                from .tpu_ac import TpuAdaptiveAcBlock
                transformer_block = TpuAdaptiveAcBlock(
                    transformer_block, layer_id=layer_id, compile_block=(compile_mode != "off")
                )
            else:
                if compile_mode == "inside_ac":
                    transformer_block = torch.compile(
                        transformer_block, backend="tpu", fullgraph=True, dynamic=False
                    )
                transformer_block = ptd_checkpoint_wrapper(transformer_block, preserve_rng_state=False)
                if compile_mode == "outside_ac":
                    transformer_block = torch.compile(
                        transformer_block, backend="tpu", fullgraph=True, dynamic=False
                    )
        else:
            transformer_block = ptd_checkpoint_wrapper(transformer_block, preserve_rng_state=False)
        model.blocks[layer_id] = transformer_block


def shard_model(model,
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32):
    mp_policy = MixedPrecisionPolicy(
        param_dtype=param_dtype,
        reduce_dtype=reduce_dtype,
        cast_forward_inputs=False,
    )
    fsdp_config = {"mp_policy": mp_policy, "reshard_after_forward": True}

    if device_type() == "tpu":
        import os
        fsdp_gran = os.environ.get("LBVA_TPU_FSDP", "30")
        reshard_env = os.environ.get("LBVA_TPU_RESHARD_AFTER_FWD", "auto")
        tpu_fsdp_cfg = {"mp_policy": mp_policy, "reshard_after_forward": (reshard_env != "0")}
        for block in model.blocks:
            if fsdp_gran == "120":
                if os.environ.get("LBVA_TPU_COMPILE", "inside_ac") != "off":
                    raise ValueError(
                        "LBVA_TPU_FSDP=120 shards submodules inside compiled blocks and requires "
                        "LBVA_TPU_COMPILE=off (use LBVA_TPU_FSDP=30 with torch.compile)."
                    )
                inner = getattr(block, "_block", block)
                fully_shard(inner.attn1, **tpu_fsdp_cfg)
                fully_shard(inner.attn2, **tpu_fsdp_cfg)
                fully_shard(inner.ffn, **tpu_fsdp_cfg)
            fully_shard(block, **tpu_fsdp_cfg)
        # Omit explicit reshard_after_forward on root so FSDP2 applies its standard root policy.
        fully_shard(model, mp_policy=mp_policy)
        if os.environ.get("LBVA_TPU_FSDP_PREFETCH", "0") == "1":
            n_pf = int(os.environ.get("LBVA_TPU_FSDP_PREFETCH_N", "1"))
            blocks = list(model.blocks)
            for i in range(len(blocks) - 1):
                blocks[i].set_modules_to_forward_prefetch(blocks[i + 1:i + 1 + n_pf])
            for i in range(len(blocks) - 1, 0, -1):
                blocks[i].set_modules_to_backward_prefetch(blocks[max(0, i - n_pf):i][::-1])
        return model
    else:
        for block in model.blocks:
            fully_shard(block.attn1, **fsdp_config)
            fully_shard(block.attn2, **fsdp_config)
            fully_shard(block.ffn, **fsdp_config)
            fully_shard(block, **fsdp_config)
        fully_shard(model, **fsdp_config)
        return model


def free_model(model):
    del model
    gc.collect()
    empty_cache()
