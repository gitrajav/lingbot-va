# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
"""torch_tpu bridge for the Diffusion-Forcing block-sparse attention kernel.

Registers forward and backward Pallas kernels as torch custom ops through
torch.tpu.pallas.jax_op and wraps them in autograd.Functions.
  - BF16 self-attention (L > 4096) defaults to vendored Tokamax Splash Attention
    (LBVA_TPU_SPLASH_BACKEND=tokamax|jax_splash) with 1D dynamic active-block MaskInfo,
    single-pass fused backward (dq_reduction_steps=3, use_base2_exp=True), and on-TPU
    partial block mask materialization (0 recompiles across all chunk/window pairs).
    JAX Splash Attention remains intact as a selectable fallback.
  - Short self-attention (L <= 4096) uses exact on-device FP32 dense DF attention.
  - Float32 I/O and cross-attention use the HIGHEST-precision custom Pallas kernel.
DeviceMask buffers are cached and updated in-place per static shape key so torch.compile sees
stable object identities and tensor shapes with 0 recompiles across steps.
"""
import math
import os

import jax
import torch

from . import tpu_attention as ta
from . import tpu_attention_kernel as tk

_jax_op = torch.tpu.pallas.jax_op


@_jax_op("lbva::df_attn_fwd")
def _fwd_op(q: jax.Array, k: jax.Array, v: jax.Array, q_codes: jax.Array, kv_codes: jax.Array,
            sched: jax.Array, window: jax.Array, bq: int, bkv: int, cross: bool,
            scale: float) -> tuple[jax.Array, jax.Array]:
    return tk.attention_fwd(q, k, v, q_codes, kv_codes, sched, window, bq=bq, bkv=bkv, cross=cross, scale=scale)


@_jax_op("lbva::df_attn_bwd")
def _bwd_op(q: jax.Array, k: jax.Array, v: jax.Array, out: jax.Array, lse: jax.Array, do: jax.Array,
            q_codes: jax.Array, kv_codes: jax.Array, sched: jax.Array, sched_t: jax.Array, window: jax.Array,
            bq: int, bkv: int, cross: bool, scale: float) -> tuple[jax.Array, jax.Array, jax.Array]:
    return tk.attention_bwd(q, k, v, out, lse, do, q_codes, kv_codes, sched, sched_t, window, bq=bq, bkv=bkv,
                            cross=cross, scale=scale)


@_jax_op("lbva::df_splash_masks")
def _splash_masks_op(q_codes: jax.Array, p_qi: jax.Array, p_kvi: jax.Array, window: jax.Array,
                     bq: int, bkv: int) -> tuple[jax.Array, jax.Array]:
    return tk.build_partial_masks(q_codes, p_qi, p_kvi, window, bq=bq, bkv=bkv)


@_jax_op("lbva::df_splash_fwd")
def _splash_fwd_op(q: jax.Array, k: jax.Array, v: jax.Array, q_codes: jax.Array,
                   fwd_dn: jax.Array, fwd_bm: jax.Array, fwd_mn: jax.Array, partial_blocks: jax.Array,
                   bq: int, bkv: int, scale: float) -> tuple[jax.Array, jax.Array]:
    return tk.splash_self_fwd(q, k, v, q_codes, fwd_dn, fwd_bm, fwd_mn, partial_blocks,
                              bq=bq, bkv=bkv, scale=scale)


@_jax_op("lbva::df_splash_bwd")
def _splash_bwd_op(q: jax.Array, k: jax.Array, v: jax.Array, out: jax.Array, lse: jax.Array, do: jax.Array,
                   q_codes: jax.Array, fwd_dn: jax.Array, fwd_bm: jax.Array, fwd_mn: jax.Array,
                   dkv_dn: jax.Array, dkv_bm: jax.Array, dkv_mn: jax.Array,
                   partial_blocks: jax.Array, partial_blocks_t: jax.Array,
                   bq: int, bkv: int, scale: float) -> tuple[jax.Array, jax.Array, jax.Array]:
    return tk.splash_self_bwd(q, k, v, out, lse, do, q_codes,
                              fwd_dn, fwd_bm, fwd_mn, dkv_dn, dkv_bm, dkv_mn,
                              partial_blocks, partial_blocks_t, bq=bq, bkv=bkv, scale=scale)


@_jax_op("lbva::df_tokamax_masks")
def _tokamax_masks_op(q_codes: jax.Array, p_qi: jax.Array, p_kvi: jax.Array, window: jax.Array,
                      bq: int, bkv: int) -> tuple[jax.Array, jax.Array]:
    return tk.build_tokamax_partial_masks(q_codes, p_qi, p_kvi, window, bq=bq, bkv=bkv)


@_jax_op("lbva::df_tokamax_fwd")
def _tokamax_fwd_op(q: jax.Array, k: jax.Array, v: jax.Array, q_codes: jax.Array,
                    fwd_rows: jax.Array, fwd_cols: jax.Array, fwd_bm: jax.Array, fwd_mn: jax.Array,
                    fwd_num_active: jax.Array, partial_blocks: jax.Array,
                    bq: int, bkv: int, bkv_compute: int, scale: float,
                    use_base2_exp: bool, use_exp_sched: bool) -> tuple[jax.Array, jax.Array]:
    return tk.tokamax_self_fwd(
        q, k, v, q_codes,
        fwd_rows, fwd_cols, fwd_bm, fwd_mn, fwd_num_active, partial_blocks,
        bq=bq, bkv=bkv, bkv_compute=bkv_compute, scale=scale,
        use_base2_exp=use_base2_exp, use_exp_sched=use_exp_sched,
    )


@_jax_op("lbva::df_tokamax_bwd")
def _tokamax_bwd_op(q: jax.Array, k: jax.Array, v: jax.Array, out: jax.Array, lse: jax.Array, do: jax.Array,
                    q_codes: jax.Array,
                    dkv_rows: jax.Array, dkv_cols: jax.Array, dkv_bm: jax.Array, dkv_mn: jax.Array,
                    dkv_num_active: jax.Array, partial_blocks_t: jax.Array,
                    bq: int, bkv: int, bkv_dkv_compute: int, scale: float,
                    use_base2_exp: bool, dq_reduction_steps: int, fp32_grads: bool) -> tuple[jax.Array, jax.Array, jax.Array]:
    return tk.tokamax_self_bwd(
        q, k, v, out, lse, do, q_codes,
        dkv_rows, dkv_cols, dkv_bm, dkv_mn, dkv_num_active, partial_blocks_t,
        bq=bq, bkv=bkv, bkv_dkv_compute=bkv_dkv_compute, scale=scale,
        use_base2_exp=use_base2_exp, dq_reduction_steps=dq_reduction_steps, fp32_grads=fp32_grads,
    )


def _maybe_register_fake(op, fn):
    if hasattr(op, "register_fake"):
        op.register_fake(fn)


def _fake_attn_fwd(q, k, v, *_args):
    return (
        torch.empty((q.shape[0], q.shape[1], v.shape[2]), dtype=q.dtype, device=q.device),
        torch.empty((q.shape[0], q.shape[1]), dtype=torch.float32, device=q.device),
    )


def _fake_attn_bwd(q, k, v, *_args):
    return (
        torch.empty_like(q, memory_format=torch.contiguous_format),
        torch.empty_like(k, memory_format=torch.contiguous_format),
        torch.empty_like(v, memory_format=torch.contiguous_format),
    )


_maybe_register_fake(
    _fwd_op,
    lambda q, k, v, q_codes, kv_codes, sched, window, bq, bkv, cross, scale: _fake_attn_fwd(q, k, v),
)
_maybe_register_fake(
    _bwd_op,
    lambda q, k, v, out, lse, do, q_codes, kv_codes, sched, sched_t, window, bq, bkv, cross, scale: _fake_attn_bwd(
        q, k, v
    ),
)
_maybe_register_fake(
    _splash_masks_op,
    lambda q_codes, p_qi, p_kvi, window, bq, bkv: (
        torch.empty((p_qi.shape[0], bq, bkv), dtype=torch.bool, device=q_codes.device),
        torch.empty((p_qi.shape[0], bkv, bq), dtype=torch.bool, device=q_codes.device),
    ),
)
_maybe_register_fake(
    _splash_fwd_op,
    lambda q, k, v, q_codes, fwd_dn, fwd_bm, fwd_mn, partial_blocks, bq, bkv, scale: _fake_attn_fwd(q, k, v),
)
_maybe_register_fake(
    _splash_bwd_op,
    lambda q, k, v, out, lse, do, q_codes, fwd_dn, fwd_bm, fwd_mn, dkv_dn, dkv_bm, dkv_mn, partial_blocks, partial_blocks_t, bq, bkv, scale: _fake_attn_bwd(
        q, k, v
    ),
)
_maybe_register_fake(
    _tokamax_masks_op,
    lambda q_codes, p_qi, p_kvi, window, bq, bkv: (
        torch.empty((p_qi.shape[0], bq, bkv), dtype=torch.int8, device=q_codes.device),
        torch.empty((p_qi.shape[0], bkv, bq), dtype=torch.int8, device=q_codes.device),
    ),
)
_maybe_register_fake(
    _tokamax_fwd_op,
    lambda q, k, v, q_codes, fwd_rows, fwd_cols, fwd_bm, fwd_mn, fwd_num_active, partial_blocks, bq, bkv, bkv_compute, scale, use_base2_exp, use_exp_sched: _fake_attn_fwd(
        q, k, v
    ),
)
_maybe_register_fake(
    _tokamax_bwd_op,
    lambda q, k, v, out, lse, do, q_codes, dkv_rows, dkv_cols, dkv_bm, dkv_mn, dkv_num_active, partial_blocks_t, bq, bkv, bkv_dkv_compute, scale, use_base2_exp, dq_reduction_steps, fp32_grads: _fake_attn_bwd(
        q, k, v
    ),
)


def _splash_backend_for_len(seq_len: int) -> str:
    backend = os.environ.get("LBVA_TPU_SPLASH_BACKEND", "tokamax").strip().lower()
    if backend not in ("tokamax", "jax_splash"):
        raise ValueError(f"Unsupported LBVA_TPU_SPLASH_BACKEND={backend!r}; expected 'tokamax' or 'jax_splash'")
    max_len = int(os.environ.get("LBVA_TPU_TOKAMAX_MAX_LEN", "0"))
    if backend == "tokamax" and max_len > 0 and seq_len > max_len:
        return "jax_splash"
    return backend


def _tokamax_cfg_for_len(seq_len: int):
    want_bq = int(os.environ.get("LBVA_TPU_TOKAMAX_BQ", str(ta.SPLASH_BLOCK_Q)))
    want_bkv = int(os.environ.get("LBVA_TPU_TOKAMAX_BKV", str(ta.SPLASH_BLOCK_KV)))
    bq = want_bq if (want_bq > 0 and seq_len % want_bq == 0) else ta.SPLASH_BLOCK_Q
    bkv = want_bkv if (want_bkv > 0 and seq_len % want_bkv == 0) else ta.SPLASH_BLOCK_KV
    bkvc = int(os.environ.get("LBVA_TPU_TOKAMAX_BKVC", str(bkv)))
    bkv_dkvc = int(os.environ.get("LBVA_TPU_TOKAMAX_BKV_DKVC", str(bkv)))
    if bkvc <= 0 or bkv % bkvc != 0 or bkvc % 128 != 0:
        bkvc = bkv
    if bkv_dkvc <= 0 or bkv % bkv_dkvc != 0 or bkv_dkvc % 128 != 0:
        bkv_dkvc = bkv
    use_base2 = os.environ.get("LBVA_TPU_TOKAMAX_BASE2_EXP", "1") == "1"
    use_exp_sched = os.environ.get("LBVA_TPU_TOKAMAX_EXP_SCHED", "0") == "1"
    dq_steps = int(os.environ.get("LBVA_TPU_TOKAMAX_DQ_STEPS", "3"))
    fp32_grads = os.environ.get("LBVA_TPU_TOKAMAX_FP32_GRADS", "0") == "1"
    return bq, bkv, bkvc, bkv_dkvc, use_base2, use_exp_sched, dq_steps, fp32_grads


class _DfAttn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, q, k, v, q_codes, kv_codes, sched, sched_t, window, bq, bkv, cross, scale):
        out, lse = _fwd_op(q, k, v, q_codes, kv_codes, sched, window, bq, bkv, cross, scale)
        ctx.save_for_backward(q, k, v, out, lse, q_codes, kv_codes, sched, sched_t, window)
        ctx.cfg = (bq, bkv, cross, scale)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, do):
        q, k, v, out, lse, q_codes, kv_codes, sched, sched_t, window = ctx.saved_tensors
        bq, bkv, cross, scale = ctx.cfg
        dq, dk, dv = _bwd_op(q, k, v, out, lse, do.contiguous(), q_codes, kv_codes, sched, sched_t, window,
                             bq, bkv, cross, scale)
        return dq, dk, dv, None, None, None, None, None, None, None, None, None


class _DfSplashAttn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, q, k, v, q_codes, fwd_dn, fwd_bm, fwd_mn, dkv_dn, dkv_bm, dkv_mn,
                p_blocks, p_blocks_t, bq, bkv, scale):
        out, lse = _splash_fwd_op(q, k, v, q_codes, fwd_dn, fwd_bm, fwd_mn, p_blocks, bq, bkv, scale)
        ctx.save_for_backward(q, k, v, out, lse, q_codes, fwd_dn, fwd_bm, fwd_mn,
                              dkv_dn, dkv_bm, dkv_mn, p_blocks, p_blocks_t)
        ctx.cfg = (bq, bkv, scale)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, do):
        (q, k, v, out, lse, q_codes, fwd_dn, fwd_bm, fwd_mn,
         dkv_dn, dkv_bm, dkv_mn, p_blocks, p_blocks_t) = ctx.saved_tensors
        bq, bkv, scale = ctx.cfg
        dq, dk, dv = _splash_bwd_op(
            q, k, v, out, lse, do.contiguous(), q_codes,
            fwd_dn, fwd_bm, fwd_mn, dkv_dn, dkv_bm, dkv_mn,
            p_blocks, p_blocks_t, bq, bkv, scale,
        )
        return dq, dk, dv, None, None, None, None, None, None, None, None, None, None, None, None


class _DfSplashAttnReuse(torch.autograd.Function):
    """Backward-only Splash Attention reusing saved (out, lse) from forward without recomputing fwd."""

    @staticmethod
    def forward(ctx, q, k, v, out_saved, lse_saved, q_codes, fwd_dn, fwd_bm, fwd_mn,
                dkv_dn, dkv_bm, dkv_mn, p_blocks, p_blocks_t, bq, bkv, scale):
        ctx.save_for_backward(q, k, v, out_saved, lse_saved, q_codes, fwd_dn, fwd_bm, fwd_mn,
                              dkv_dn, dkv_bm, dkv_mn, p_blocks, p_blocks_t)
        ctx.cfg = (bq, bkv, scale)
        return out_saved.view_as(out_saved)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, do):
        (q, k, v, out, lse, q_codes, fwd_dn, fwd_bm, fwd_mn,
         dkv_dn, dkv_bm, dkv_mn, p_blocks, p_blocks_t) = ctx.saved_tensors
        bq, bkv, scale = ctx.cfg
        dq, dk, dv = _splash_bwd_op(
            q, k, v, out, lse, do.contiguous(), q_codes,
            fwd_dn, fwd_bm, fwd_mn, dkv_dn, dkv_bm, dkv_mn,
            p_blocks, p_blocks_t, bq, bkv, scale,
        )
        return dq, dk, dv, None, None, None, None, None, None, None, None, None, None, None, None, None, None


class _DfTokamaxAttn(torch.autograd.Function):
    """Tokamax Splash Attention (1D dynamic grid + fused single-pass backward)."""

    @staticmethod
    def forward(ctx, q, k, v, q_codes, fwd_rows, fwd_cols, fwd_bm, fwd_mn, fwd_na,
                dkv_rows, dkv_cols, dkv_bm, dkv_mn, dkv_na, p_blocks, p_blocks_t,
                bq, bkv, bkvc, bkv_dkvc, scale, use_base2, use_exp_sched, dq_steps, fp32_grads):
        out, lse = _tokamax_fwd_op(
            q, k, v, q_codes, fwd_rows, fwd_cols, fwd_bm, fwd_mn, fwd_na, p_blocks,
            bq, bkv, bkvc, scale, use_base2, use_exp_sched,
        )
        ctx.save_for_backward(
            q, k, v, out, lse, q_codes, dkv_rows, dkv_cols, dkv_bm, dkv_mn, dkv_na, p_blocks_t,
        )
        ctx.cfg = (bq, bkv, bkv_dkvc, scale, use_base2, dq_steps, fp32_grads)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, do):
        q, k, v, out, lse, q_codes, dkv_rows, dkv_cols, dkv_bm, dkv_mn, dkv_na, p_blocks_t = ctx.saved_tensors
        bq, bkv, bkv_dkvc, scale, use_base2, dq_steps, fp32_grads = ctx.cfg
        dq, dk, dv = _tokamax_bwd_op(
            q, k, v, out, lse, do.contiguous(), q_codes,
            dkv_rows, dkv_cols, dkv_bm, dkv_mn, dkv_na, p_blocks_t,
            bq, bkv, bkv_dkvc, scale, use_base2, dq_steps, fp32_grads,
        )
        return (dq, dk, dv) + (None,) * 22


class _DfTokamaxAttnReuse(torch.autograd.Function):
    """Backward-only Tokamax Splash Attention reusing saved (out, lse) from forward without recomputing fwd."""

    @staticmethod
    def forward(ctx, q, k, v, out_saved, lse_saved, q_codes,
                dkv_rows, dkv_cols, dkv_bm, dkv_mn, dkv_na, p_blocks_t,
                bq, bkv, bkv_dkvc, scale, use_base2, dq_steps, fp32_grads):
        ctx.save_for_backward(
            q, k, v, out_saved, lse_saved, q_codes, dkv_rows, dkv_cols, dkv_bm, dkv_mn, dkv_na, p_blocks_t,
        )
        ctx.cfg = (bq, bkv, bkv_dkvc, scale, use_base2, dq_steps, fp32_grads)
        return out_saved.view_as(out_saved)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, do):
        q, k, v, out, lse, q_codes, dkv_rows, dkv_cols, dkv_bm, dkv_mn, dkv_na, p_blocks_t = ctx.saved_tensors
        bq, bkv, bkv_dkvc, scale, use_base2, dq_steps, fp32_grads = ctx.cfg
        dq, dk, dv = _tokamax_bwd_op(
            q, k, v, out, lse, do.contiguous(), q_codes,
            dkv_rows, dkv_cols, dkv_bm, dkv_mn, dkv_na, p_blocks_t,
            bq, bkv, bkv_dkvc, scale, use_base2, dq_steps, fp32_grads,
        )
        return (dq, dk, dv) + (None,) * 16


class SplashDeviceMask:
    """Device-resident JAX Splash Attention MaskInfo buffers (updated in-place per static_key)."""

    backend = "jax_splash"

    def __init__(self, q_codes_dev, window_dev, arrs, device):
        small = os.environ.get("LBVA_TPU_SPLASH_SMEM_SMALL", "0") == "1"
        bm_dt = torch.int8 if small else torch.int32
        ix_dt = torch.int16 if small else torch.int32
        self._bm_dt, self._ix_dt = bm_dt, ix_dt
        self.fwd_dn = arrs["fwd_data_next"].to(device=device, dtype=ix_dt)
        self.fwd_bm = arrs["fwd_block_mask"].to(device=device, dtype=bm_dt)
        self.fwd_mn = arrs["fwd_mask_next"].to(device=device, dtype=ix_dt)
        self.dkv_dn = arrs["dkv_data_next"].to(device=device, dtype=ix_dt)
        self.dkv_bm = arrs["dkv_block_mask"].to(device=device, dtype=bm_dt)
        self.dkv_mn = arrs["dkv_mask_next"].to(device=device, dtype=ix_dt)
        self.p_qi = arrs["p_qi"].to(device=device, dtype=torch.int32)
        self.p_kvi = arrs["p_kvi"].to(device=device, dtype=torch.int32)
        self.bq, self.bkv = arrs["bq"], arrs["bkv"]
        self.static_key = arrs["static_key"]
        pb, pbt = _splash_masks_op(q_codes_dev, self.p_qi, self.p_kvi, window_dev, self.bq, self.bkv)
        self.p_blocks = pb
        self.p_blocks_t = pbt

    def update_inplace(self, q_codes_dev, window_dev, arrs):
        self.fwd_dn.copy_(arrs["fwd_data_next"].to(dtype=self._ix_dt))
        self.fwd_bm.copy_(arrs["fwd_block_mask"].to(dtype=self._bm_dt))
        self.fwd_mn.copy_(arrs["fwd_mask_next"].to(dtype=self._ix_dt))
        self.dkv_dn.copy_(arrs["dkv_data_next"].to(dtype=self._ix_dt))
        self.dkv_bm.copy_(arrs["dkv_block_mask"].to(dtype=self._bm_dt))
        self.dkv_mn.copy_(arrs["dkv_mask_next"].to(dtype=self._ix_dt))
        self.p_qi.copy_(arrs["p_qi"])
        self.p_kvi.copy_(arrs["p_kvi"])
        pb, pbt = _splash_masks_op(q_codes_dev, self.p_qi, self.p_kvi, window_dev, self.bq, self.bkv)
        self.p_blocks.copy_(pb)
        self.p_blocks_t.copy_(pbt)


class TokamaxDeviceMask:
    """Device-resident Tokamax 1D dynamic-grid MaskInfo buffers (updated in-place per static_key)."""

    backend = "tokamax"

    def __init__(self, q_codes_dev, window_dev, arrs, device, cfg):
        to = lambda t: t.to(device=device, dtype=torch.int32)  # noqa: E731
        self.fwd_rows = to(arrs["fwd_active_rows"])
        self.fwd_cols = to(arrs["fwd_active_cols"])
        self.fwd_bm = to(arrs["fwd_block_mask"])
        self.fwd_mn = to(arrs["fwd_mask_next"])
        self.fwd_na = to(arrs["fwd_num_active"])
        self.dkv_rows = to(arrs["dkv_active_rows"])
        self.dkv_cols = to(arrs["dkv_active_cols"])
        self.dkv_bm = to(arrs["dkv_block_mask"])
        self.dkv_mn = to(arrs["dkv_mask_next"])
        self.dkv_na = to(arrs["dkv_num_active"])
        self.p_qi = to(arrs["p_qi"])
        self.p_kvi = to(arrs["p_kvi"])
        self.bq, self.bkv = arrs["bq"], arrs["bkv"]
        (_, _, self.bkvc, self.bkv_dkvc, self.use_base2,
         self.use_exp_sched, self.dq_steps, self.fp32_grads) = cfg
        self.static_key = arrs["static_key"]
        pb, pbt = _tokamax_masks_op(q_codes_dev, self.p_qi, self.p_kvi, window_dev, self.bq, self.bkv)
        self.p_blocks = pb
        self.p_blocks_t = pbt

    def update_inplace(self, q_codes_dev, window_dev, arrs):
        self.fwd_rows.copy_(arrs["fwd_active_rows"])
        self.fwd_cols.copy_(arrs["fwd_active_cols"])
        self.fwd_bm.copy_(arrs["fwd_block_mask"])
        self.fwd_mn.copy_(arrs["fwd_mask_next"])
        self.fwd_na.copy_(arrs["fwd_num_active"])
        self.dkv_rows.copy_(arrs["dkv_active_rows"])
        self.dkv_cols.copy_(arrs["dkv_active_cols"])
        self.dkv_bm.copy_(arrs["dkv_block_mask"])
        self.dkv_mn.copy_(arrs["dkv_mask_next"])
        self.dkv_na.copy_(arrs["dkv_num_active"])
        self.p_qi.copy_(arrs["p_qi"])
        self.p_kvi.copy_(arrs["p_kvi"])
        pb, pbt = _tokamax_masks_op(q_codes_dev, self.p_qi, self.p_kvi, window_dev, self.bq, self.bkv)
        self.p_blocks.copy_(pb)
        self.p_blocks_t.copy_(pbt)


class DeviceMask:
    """Device-resident mask tensors for one attention call site (reusable in-place)."""

    def __init__(self, info, device, splash_arrs=None, splash_backend=None, tokamax_cfg=None, *,
                 use_splash=True, q_code=None, window=None, bq=ta.SPLASH_BLOCK_Q, bkv=ta.SPLASH_BLOCK_KV,
                 cross=False):
        to = lambda t: t.to(device=device, dtype=torch.int32)  # noqa: E731
        self._device = device
        if info is not None:
            self.q_codes = to(info.q_code)
            self.kv_codes = to(info.kv_code)
            self.sched = to((info.fwd_idx << 2) | info.fwd_kind)
            self.sched_t = to((info.dkv_idx << 2) | info.dkv_kind)
            self.window = to(info.window)
            self.bq, self.bkv, self.cross = info.bq, info.bkv, info.cross
            self.static_key = info.static_key
            self._cpu_q_code = info.q_code
            self._window_int = int(info.window[0])
            self._legacy_stale = False
        else:
            self.q_codes = to(q_code)
            self.kv_codes = None
            self.sched = None
            self.sched_t = None
            win_t = window if torch.is_tensor(window) else torch.tensor([int(window)], dtype=torch.int32)
            self.window = to(win_t)
            self.bq, self.bkv, self.cross = int(bq), int(bkv), bool(cross)
            self.static_key = (q_code.numel(), self.bq, self.bkv, self.cross)
            self._cpu_q_code = q_code
            self._window_int = int(win_t[0])
            self._legacy_stale = True
        self.splash = None
        if (not self.cross) and use_splash:
            L = self.q_codes.numel()
            backend = splash_backend or _splash_backend_for_len(L)
            if backend == "tokamax":
                cfg = tokamax_cfg or _tokamax_cfg_for_len(L)
                if splash_arrs is None:
                    splash_arrs = ta.build_tokamax_mask_arrays(self._cpu_q_code, self._window_int, cfg[0], cfg[1])
                self.splash = TokamaxDeviceMask(self.q_codes, self.window, splash_arrs, device, cfg)
            else:
                if splash_arrs is None:
                    splash_arrs = ta.build_splash_mask_arrays(self._cpu_q_code, self._window_int, self.bq, self.bkv)
                self.splash = SplashDeviceMask(self.q_codes, self.window, splash_arrs, device)

    def ensure_legacy_sched(self):
        """Materialize/refresh legacy Pallas schedule tensors on demand (FP32 or non-Splash fallback)."""
        if (not self._legacy_stale) and self.sched is not None and self.sched_t is not None and self.kv_codes is not None:
            return
        info = ta.build_block_mask_info(
            self._cpu_q_code, self._cpu_q_code, self._window_int, cross=False, bq=self.bq, bkv=self.bkv
        )
        to = lambda t: t.to(device=self._device, dtype=torch.int32)  # noqa: E731
        sched = (info.fwd_idx << 2) | info.fwd_kind
        sched_t = (info.dkv_idx << 2) | info.dkv_kind
        if self.kv_codes is not None and self.kv_codes.shape == info.kv_code.shape:
            self.kv_codes.copy_(info.kv_code.to(dtype=torch.int32))
        else:
            self.kv_codes = to(info.kv_code)
        if self.sched is not None and self.sched.shape == sched.shape:
            self.sched.copy_(sched.to(dtype=torch.int32))
        else:
            self.sched = to(sched)
        if self.sched_t is not None and self.sched_t.shape == sched_t.shape:
            self.sched_t.copy_(sched_t.to(dtype=torch.int32))
        else:
            self.sched_t = to(sched_t)
        self._legacy_stale = False

    def update_inplace(self, info: ta.BlockMaskInfo, splash_arrs=None):
        self.q_codes.copy_(info.q_code.to(dtype=torch.int32))
        self.kv_codes.copy_(info.kv_code.to(dtype=torch.int32))
        self.sched.copy_(((info.fwd_idx << 2) | info.fwd_kind).to(dtype=torch.int32))
        self.sched_t.copy_(((info.dkv_idx << 2) | info.dkv_kind).to(dtype=torch.int32))
        self.window.copy_(info.window.to(dtype=torch.int32))
        self._cpu_q_code = info.q_code
        self._window_int = int(info.window[0])
        self._legacy_stale = False
        if self.splash is not None and splash_arrs is not None:
            self.splash.update_inplace(self.q_codes, self.window, splash_arrs)

    def update_splash_or_dense_inplace(self, q_code, window_size, splash_arrs=None):
        self.q_codes.copy_(q_code.to(dtype=torch.int32))
        self.window.copy_(torch.tensor([int(window_size)], dtype=torch.int32))
        self._cpu_q_code = q_code
        self._window_int = int(window_size)
        self._legacy_stale = True
        if self.splash is not None and splash_arrs is not None:
            self.splash.update_inplace(self.q_codes, self.window, splash_arrs)


def _dense_self_attn_f32(q, k, v, q_codes, window, scale):
    """Exact FP32 Diffusion-Forcing self-attention on device for short sequences (L <= 4096).

    Avoids Splash Attention's 7-bit BF16 MXU truncation of P/dS on short sequences where
    pretrained frame-0 attention-sink tokens dominate every query row and amplify BF16 rounding.
    """
    sq = q_codes >> 20
    fq = (q_codes >> 1) & ((1 << 19) - 1)
    nq = q_codes & 1
    ok = (sq[:, None] > 0) & (sq[:, None] == sq[None, :])
    d = fq[:, None] - fq[None, :]
    c2c = (nq[:, None] == 1) & (nq[None, :] == 1) & (d >= 0)
    n2c = (nq[:, None] == 0) & (nq[None, :] == 1) & (d > 0)
    n2n = (nq[:, None] == 0) & (nq[None, :] == 0) & (d == 0)
    m = ok & (c2c | n2c | n2n) & (d.abs() <= window)
    any_ = m.any(dim=-1, keepdim=True)
    valid = (q_codes != 0) & any_.squeeze(-1)
    qf, kf, vf = q.float(), k.float(), v.float()
    sc = torch.matmul(qf, kf.transpose(-1, -2)) * scale
    sc = sc.masked_fill(~m[None], -1e30)
    sc = torch.where(valid[None, :, None], sc, torch.zeros_like(sc))
    p = torch.softmax(sc, dim=-1) * valid[None, :, None].float()
    return torch.matmul(p, vf).to(q.dtype)


def df_attention(q, k, v, mask: DeviceMask, scale=None):
    """q, k, v: [H, L, D] on TPU. Returns [H, Lq, D]."""
    scale = 1.0 / math.sqrt(q.shape[-1]) if scale is None else float(scale)
    dense_max = int(os.environ.get("LBVA_TPU_DENSE_F32_MAX_LEN", "4096"))
    if (not mask.cross) and dense_max > 0 and q.shape[1] <= dense_max:
        return _dense_self_attn_f32(q, k, v, mask.q_codes, mask.window, scale)
    if (not mask.cross) and q.dtype == torch.bfloat16 and mask.splash is not None and os.environ.get("LBVA_TPU_USE_SPLASH", "1") == "1":
        sp = mask.splash
        if getattr(sp, "backend", "jax_splash") == "tokamax":
            return _DfTokamaxAttn.apply(
                q.contiguous(), k.contiguous(), v.contiguous(), mask.q_codes,
                sp.fwd_rows, sp.fwd_cols, sp.fwd_bm, sp.fwd_mn, sp.fwd_na,
                sp.dkv_rows, sp.dkv_cols, sp.dkv_bm, sp.dkv_mn, sp.dkv_na,
                sp.p_blocks, sp.p_blocks_t,
                sp.bq, sp.bkv, sp.bkvc, sp.bkv_dkvc, scale,
                sp.use_base2, sp.use_exp_sched, sp.dq_steps, sp.fp32_grads,
            )
        return _DfSplashAttn.apply(
            q.contiguous(), k.contiguous(), v.contiguous(), mask.q_codes,
            sp.fwd_dn, sp.fwd_bm, sp.fwd_mn, sp.dkv_dn, sp.dkv_bm, sp.dkv_mn,
            sp.p_blocks, sp.p_blocks_t, sp.bq, sp.bkv, scale,
        )
    if not mask.cross:
        mask.ensure_legacy_sched()
    return _DfAttn.apply(q.contiguous(), k.contiguous(), v.contiguous(), mask.q_codes, mask.kv_codes, mask.sched,
                         mask.sched_t, mask.window, mask.bq, mask.bkv, mask.cross, scale)


class TpuDfAttnFunc(torch.nn.Module):
    """Drop-in for FlexAttnFunc on TPU: same call signature, masks set per step by init_mask."""

    self_mask = None
    cross_mask = None
    _mask_cache = {}

    def __init__(self, is_cross=False):
        super().__init__()
        self.is_cross = is_cross

    def forward(self, query, key, value, dtype=torch.bfloat16):
        # query/key/value: [1, L, H, D] (upstream packs the whole micro batch into one sequence).
        assert query.shape[0] == 1
        half = lambda x: x if x.dtype in (torch.float16, torch.bfloat16) else x.to(dtype)  # noqa: E731
        q, k, v = (half(x[0]).transpose(0, 1) for x in (query, key, value))
        q, k = q.to(v.dtype), k.to(v.dtype)
        mask = TpuDfAttnFunc.cross_mask if self.is_cross else TpuDfAttnFunc.self_mask
        out = df_attention(q, k, v, mask)
        return out.transpose(0, 1)[None]

    def forward_save(self, query, key, value, dtype=torch.bfloat16):
        """Run BF16 Splash self-attention forward and return (out_[1,L,H,D], out_[H,L,D], lse_[H,L])."""
        assert query.shape[0] == 1 and not self.is_cross
        half = lambda x: x if x.dtype in (torch.float16, torch.bfloat16) else x.to(dtype)  # noqa: E731
        q, k, v = (half(x[0]).transpose(0, 1) for x in (query, key, value))
        q, k = q.to(v.dtype), k.to(v.dtype)
        mask = TpuDfAttnFunc.self_mask
        sp = mask.splash
        scale = 1.0 / math.sqrt(q.shape[-1])
        if getattr(sp, "backend", "jax_splash") == "tokamax":
            out, lse = _tokamax_fwd_op(
                q.contiguous(), k.contiguous(), v.contiguous(), mask.q_codes,
                sp.fwd_rows, sp.fwd_cols, sp.fwd_bm, sp.fwd_mn, sp.fwd_na, sp.p_blocks,
                sp.bq, sp.bkv, sp.bkvc, scale, sp.use_base2, sp.use_exp_sched,
            )
        else:
            out, lse = _splash_fwd_op(
                q.contiguous(), k.contiguous(), v.contiguous(), mask.q_codes,
                sp.fwd_dn, sp.fwd_bm, sp.fwd_mn, sp.p_blocks, sp.bq, sp.bkv, scale,
            )
        return out.transpose(0, 1)[None], out, lse

    def forward_reuse(self, query, key, value, out_saved, lse_saved, dtype=torch.bfloat16):
        """Reuse saved (out, lse) during AC backward recompute to avoid re-running Splash forward."""
        assert query.shape[0] == 1 and not self.is_cross
        half = lambda x: x if x.dtype in (torch.float16, torch.bfloat16) else x.to(dtype)  # noqa: E731
        q, k, v = (half(x[0]).transpose(0, 1) for x in (query, key, value))
        q, k = q.to(v.dtype), k.to(v.dtype)
        mask = TpuDfAttnFunc.self_mask
        sp = mask.splash
        scale = 1.0 / math.sqrt(q.shape[-1])
        if getattr(sp, "backend", "jax_splash") == "tokamax":
            out = _DfTokamaxAttnReuse.apply(
                q.contiguous(), k.contiguous(), v.contiguous(), out_saved, lse_saved, mask.q_codes,
                sp.dkv_rows, sp.dkv_cols, sp.dkv_bm, sp.dkv_mn, sp.dkv_na, sp.p_blocks_t,
                sp.bq, sp.bkv, sp.bkv_dkvc, scale, sp.use_base2, sp.dq_steps, sp.fp32_grads,
            )
        else:
            out = _DfSplashAttnReuse.apply(
                q.contiguous(), k.contiguous(), v.contiguous(), out_saved, lse_saved, mask.q_codes,
                sp.fwd_dn, sp.fwd_bm, sp.fwd_mn, sp.dkv_dn, sp.dkv_bm, sp.dkv_mn,
                sp.p_blocks, sp.p_blocks_t, sp.bq, sp.bkv, scale,
            )
        return out.transpose(0, 1)[None]

    @staticmethod
    def init_mask(latent_shape, action_shape, padded_length, chunk_size, window_size, patch_size, device):
        cache_ok = torch.is_grad_enabled()
        with torch.no_grad():
            seq, frame, noise, text = ta.build_mask_ids(latent_shape, action_shape, padded_length, chunk_size,
                                                        patch_size)
            code = ta.encode_codes(seq, frame, noise)
            L = code.numel()
            dense_max = int(os.environ.get("LBVA_TPU_DENSE_F32_MAX_LEN", "4096"))
            is_dense = dense_max > 0 and L <= dense_max
            use_sp = (not is_dense) and os.environ.get("LBVA_TPU_USE_SPLASH", "1") == "1"

            if is_dense:
                skey = ("self_dense", L, str(device))
                if skey in TpuDfAttnFunc._mask_cache:
                    dm = TpuDfAttnFunc._mask_cache[skey]
                    dm.update_splash_or_dense_inplace(code, window_size, splash_arrs=None)
                else:
                    dm = DeviceMask(None, device, use_splash=False, q_code=code, window=window_size)
                    if cache_ok:
                        TpuDfAttnFunc._mask_cache[skey] = dm
            elif use_sp:
                backend = _splash_backend_for_len(L)
                tokamax_cfg = None
                max_ch = max(4, int(chunk_size))
                max_win = max(64, int(window_size))
                if backend == "tokamax":
                    tokamax_cfg = _tokamax_cfg_for_len(L)
                    bq, bkv = tokamax_cfg[0], tokamax_cfg[1]
                    a_cap, p_cap = ta.tokamax_caps_for_shape(
                        latent_shape, action_shape, padded_length, patch_size,
                        bq=bq, bkv=bkv, max_chunk=max_ch, max_win=max_win,
                    )
                    splash_arrs = ta.build_tokamax_mask_arrays(
                        code, window_size, bq=bq, bkv=bkv, a_cap=a_cap, p_cap=p_cap
                    )
                else:
                    bq, bkv = ta.SPLASH_BLOCK_Q, ta.SPLASH_BLOCK_KV
                    w_fwd, w_dkv, p_cap = ta.splash_caps_for_shape(
                        latent_shape, action_shape, padded_length, patch_size,
                        bq=bq, bkv=bkv, max_chunk=max_ch, max_win=max_win,
                    )
                    splash_arrs = ta.build_splash_mask_arrays(
                        code, window_size, bq=bq, bkv=bkv, w_fwd=w_fwd, w_dkv=w_dkv, p_cap=p_cap
                    )
                skey = ("self_splash", backend, tokamax_cfg, splash_arrs["static_key"], str(device))
                if skey in TpuDfAttnFunc._mask_cache:
                    dm = TpuDfAttnFunc._mask_cache[skey]
                    dm.update_splash_or_dense_inplace(code, window_size, splash_arrs=splash_arrs)
                else:
                    dm = DeviceMask(
                        None, device, splash_arrs=splash_arrs,
                        splash_backend=backend, tokamax_cfg=tokamax_cfg,
                        use_splash=True, q_code=code, window=window_size, bq=bq, bkv=bkv,
                    )
                    if cache_ok:
                        TpuDfAttnFunc._mask_cache[skey] = dm
            else:
                self_info = ta.build_block_mask_info(code, code, window_size)
                skey = ("self_pallas", self_info.static_key, str(device))
                if skey in TpuDfAttnFunc._mask_cache:
                    dm = TpuDfAttnFunc._mask_cache[skey]
                    dm.update_inplace(self_info, splash_arrs=None)
                else:
                    dm = DeviceMask(self_info, device, use_splash=False)
                    if cache_ok:
                        TpuDfAttnFunc._mask_cache[skey] = dm
            TpuDfAttnFunc.self_mask = dm

            tcode = ta.encode_codes(text)
            cinfo = ta.build_block_mask_info(ta.encode_codes(seq), tcode, 0, cross=True, bkv=_text_block(tcode.numel()))
            ckey = ("cross", cinfo.static_key, str(device))
            if ckey in TpuDfAttnFunc._mask_cache:
                cdm = TpuDfAttnFunc._mask_cache[ckey]
                cdm.update_inplace(cinfo)
            else:
                cdm = DeviceMask(cinfo, device)
                if cache_ok:
                    TpuDfAttnFunc._mask_cache[ckey] = cdm
            TpuDfAttnFunc.cross_mask = cdm


def _text_block(n):
    for b in (512, 256, 128):
        if n % b == 0:
            return b
    raise ValueError(f"text length {n} must be a multiple of 128")
