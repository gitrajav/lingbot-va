# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
"""Adaptive per-sequence-length activation checkpointing wrapper for TPU blocks.

Compiled per block with torch.compile(backend='tpu', fullgraph=True, dynamic=False). Depending on the
bucket sequence length L:
  - LBVA_TPU_DENSE_F32_MAX_LEN < L <= LBVA_TPU_NO_AC_MAX_LEN: skip outer AC on all 30 blocks (0 recompute).
  - LBVA_TPU_SAVE_SPLASH_MIN_LEN <= L <= LBVA_TPU_SAVE_SPLASH_MAX_LEN: SaveSplash AC.
    Runs SplashAttention forward ONCE (under no_grad), saves only (out, lse) (~0.35 GiB/layer
    at L=60,928 = ~10.6 GiB for all 30 blocks), and in backward recomputes only the cheap
    projections/FFN while feeding saved (out, lse) directly into Splash backward.
  - Otherwise: full outer activation checkpointing via torch.utils.checkpoint.
"""
import importlib
import os

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


class _SaveSplashCheckpointFn(torch.autograd.Function):
    """Selective AC that saves only block inputs + SplashAttention (out, lse)."""

    @staticmethod
    def forward(ctx, c_fwd, c_rec, hidden_states, encoder_hidden_states, temb, rotary_emb, adaln_spec):
        with torch.no_grad():
            y, splash_o, splash_lse = c_fwd(hidden_states, encoder_hidden_states, temb, rotary_emb, adaln_spec)
        ctx.c_rec = c_rec
        ctx.adaln_spec = adaln_spec
        ctx.save_for_backward(hidden_states, encoder_hidden_states, temb, rotary_emb, splash_o, splash_lse)
        return y

    @staticmethod
    def backward(ctx, grad_y):
        hidden_states, encoder_hidden_states, temb, rotary_emb, splash_o, splash_lse = ctx.saved_tensors
        h_req = hidden_states.detach().requires_grad_(hidden_states.requires_grad)
        e_req = encoder_hidden_states.detach().requires_grad_(encoder_hidden_states.requires_grad)
        t_req = temb.detach().requires_grad_(temb.requires_grad)
        with torch.enable_grad():
            y = ctx.c_rec(h_req, e_req, t_req, rotary_emb, ctx.adaln_spec, splash_o, splash_lse)
        torch.autograd.backward(y, grad_y)
        return None, None, h_req.grad, e_req.grad, t_req.grad, None, None


class TpuAdaptiveAcBlock(nn.Module):

    def __init__(self, block: nn.Module, layer_id: int, compile_block: bool = True):
        super().__init__()
        self.layer_id = int(layer_id)
        self.attn_mode = getattr(block, "attn_mode", "tpu_df")
        # Keep raw block as the sole registered child so state_dict() has zero duplicate keys.
        self._block = block
        pkg = block.__class__.__module__.rsplit(".", 1)[0]
        try:
            adaln_mod = importlib.import_module(f"{pkg}.tpu_adaln")
        except ModuleNotFoundError:
            parent_pkg = __name__.rsplit(".", 2)[0] if __name__.count(".") >= 2 else ""
            adaln_mod = importlib.import_module(
                f"{parent_pkg}.modules.tpu_adaln" if parent_pkg else "modules.tpu_adaln"
            )
        self.__dict__["_tpu_adaln"] = adaln_mod
        if compile_block:
            self.__dict__["_c_std"] = torch.compile(self._run_std, backend="tpu", fullgraph=True, dynamic=False)
            self.__dict__["_c_fwd"] = torch.compile(self._run_fwd_save, backend="tpu", fullgraph=True, dynamic=False)
            self.__dict__["_c_rec"] = torch.compile(self._run_recomp, backend="tpu", fullgraph=True, dynamic=False)
        else:
            self.__dict__["_c_std"] = self._run_std
            self.__dict__["_c_fwd"] = self._run_fwd_save
            self.__dict__["_c_rec"] = self._run_recomp

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            block = self._modules.get("_block")
            if block is not None and hasattr(block, name):
                return getattr(block, name)
            raise

    def _run_std(self, hidden_states, encoder_hidden_states, temb, rotary_emb, update_cache, cache_name):
        return self._block(
            hidden_states, encoder_hidden_states, temb, rotary_emb,
            update_cache=update_cache, cache_name=cache_name,
        )

    def _run_fwd_save(self, hidden_states, encoder_hidden_states, temb, rotary_emb, adaln_spec):
        return self._tpu_adaln.transformer_block_forward(
            self._block, hidden_states, encoder_hidden_states, temb, rotary_emb, adaln_spec,
            return_splash=True,
        )

    def _run_recomp(self, hidden_states, encoder_hidden_states, temb, rotary_emb, adaln_spec, splash_o, splash_lse):
        return self._tpu_adaln.transformer_block_forward(
            self._block, hidden_states, encoder_hidden_states, temb, rotary_emb, adaln_spec,
            saved_splash=(splash_o, splash_lse),
        )

    def forward(self, hidden_states, encoder_hidden_states, temb, rotary_emb, update_cache=0, cache_name='pos'):
        if not torch.is_grad_enabled():
            return self._block(
                hidden_states, encoder_hidden_states, temb, rotary_emb,
                update_cache=update_cache, cache_name=cache_name,
            )
        L = hidden_states.shape[1]
        dense_max = int(os.environ.get("LBVA_TPU_DENSE_F32_MAX_LEN", "4096"))
        no_ac_max = int(os.environ.get("LBVA_TPU_NO_AC_MAX_LEN", "8448"))
        if no_ac_max > 0 and dense_max < L <= no_ac_max:
            return self._c_std(hidden_states, encoder_hidden_states, temb, rotary_emb, update_cache, cache_name)

        ss_min = int(os.environ.get("LBVA_TPU_SAVE_SPLASH_MIN_LEN", "16384"))
        ss_max = int(os.environ.get("LBVA_TPU_SAVE_SPLASH_MAX_LEN", "106496"))
        use_splash = os.environ.get("LBVA_TPU_USE_SPLASH", "1") == "1"
        has_grad_input = (
            hidden_states.requires_grad
            or encoder_hidden_states.requires_grad
            or temb.requires_grad
        )
        attn_drop_p = getattr(getattr(self._block, "attn1", None), "to_out", None)
        attn_drop_p = getattr(attn_drop_p[1], "p", 0.0) if attn_drop_p is not None and len(attn_drop_p) > 1 else 0.0
        if (
            use_splash
            and ss_max > 0
            and max(ss_min, dense_max + 1) <= L <= ss_max
            and isinstance(cache_name, tuple)
            and hidden_states.dtype == torch.bfloat16
            and has_grad_input
            and attn_drop_p == 0.0
        ):
            attn_cls = type(self._block.attn1.attn_op)
            sm = getattr(attn_cls, "self_mask", None)
            if sm is not None and getattr(sm, "splash", None) is not None:
                return _SaveSplashCheckpointFn.apply(
                    self._c_fwd, self._c_rec, hidden_states, encoder_hidden_states, temb, rotary_emb, cache_name
                )

        return checkpoint(
            self._c_std, hidden_states, encoder_hidden_states, temb, rotary_emb, update_cache, cache_name,
            use_reentrant=False,
        )
