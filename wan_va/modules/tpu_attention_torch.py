# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
"""torch_tpu bridge for the Diffusion-Forcing block-sparse attention kernel.

Registers forward and backward Pallas kernels as torch custom ops through
torch.tpu.pallas.jax_op and wraps them in autograd.Functions.
  - BF16 self-attention uses JAX TPU Splash Attention with dynamic MaskInfo whose partial block
    masks are materialized on TPU in <1 ms (2x-3x faster than custom Pallas, 0 recompiles across
    all chunk_size / window_size combinations).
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


class SplashDeviceMask:
    """Device-resident Splash Attention MaskInfo buffers (updated in-place per static_key)."""

    def __init__(self, q_codes_dev, window_dev, arrs, device):
        import os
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


class DeviceMask:
    """Device-resident mask tensors for one attention call site (reusable in-place)."""

    def __init__(self, info: ta.BlockMaskInfo, device, splash_arrs=None):
        to = lambda t: t.to(device=device, dtype=torch.int32)  # noqa: E731
        self.q_codes = to(info.q_code)
        self.kv_codes = to(info.kv_code)
        self.sched = to((info.fwd_idx << 2) | info.fwd_kind)
        self.sched_t = to((info.dkv_idx << 2) | info.dkv_kind)
        self.window = to(info.window)
        self.bq, self.bkv, self.cross = info.bq, info.bkv, info.cross
        self.static_key = info.static_key
        self.splash = None
        if not info.cross:
            if splash_arrs is None:
                splash_arrs = ta.build_splash_mask_arrays(info.q_code, int(info.window[0]), info.bq, info.bkv)
            self.splash = SplashDeviceMask(self.q_codes, self.window, splash_arrs, device)

    def update_inplace(self, info: ta.BlockMaskInfo, splash_arrs=None):
        self.q_codes.copy_(info.q_code.to(dtype=torch.int32))
        self.kv_codes.copy_(info.kv_code.to(dtype=torch.int32))
        self.sched.copy_(((info.fwd_idx << 2) | info.fwd_kind).to(dtype=torch.int32))
        self.sched_t.copy_(((info.dkv_idx << 2) | info.dkv_kind).to(dtype=torch.int32))
        self.window.copy_(info.window.to(dtype=torch.int32))
        if self.splash is not None and splash_arrs is not None:
            self.splash.update_inplace(self.q_codes, self.window, splash_arrs)


def _dense_self_attn_f32(q, k, v, q_codes, window, scale):
    """Exact FP32 Diffusion-Forcing self-attention on device for short sequences (L <= 4096).

    Avoids JAX Splash Attention's 7-bit BF16 MXU truncation of P/dS on short sequences where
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
    valid = (q_codes != 0)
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
        return _DfSplashAttn.apply(
            q.contiguous(), k.contiguous(), v.contiguous(), mask.q_codes,
            sp.fwd_dn, sp.fwd_bm, sp.fwd_mn, sp.dkv_dn, sp.dkv_bm, sp.dkv_mn,
            sp.p_blocks, sp.p_blocks_t, sp.bq, sp.bkv, scale,
        )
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
        out = _DfSplashAttnReuse.apply(
            q.contiguous(), k.contiguous(), v.contiguous(), out_saved, lse_saved, mask.q_codes,
            sp.fwd_dn, sp.fwd_bm, sp.fwd_mn, sp.dkv_dn, sp.dkv_bm, sp.dkv_mn,
            sp.p_blocks, sp.p_blocks_t, sp.bq, sp.bkv, scale,
        )
        return out.transpose(0, 1)[None]

    @staticmethod
    @torch.no_grad()
    def init_mask(latent_shape, action_shape, padded_length, chunk_size, window_size, patch_size, device):
        seq, frame, noise, text = ta.build_mask_ids(latent_shape, action_shape, padded_length, chunk_size,
                                                    patch_size)
        code = ta.encode_codes(seq, frame, noise)
        # Fixed shape caps invariant across chunk_size (1..4) and window_size (0..64) -> 0 recompiles.
        w_fwd, w_dkv, p_cap = ta.splash_caps_for_shape(latent_shape, action_shape, padded_length, patch_size)
        splash_arrs = ta.build_splash_mask_arrays(code, window_size, w_fwd=w_fwd, w_dkv=w_dkv, p_cap=p_cap)
        # Build legacy BlockMaskInfo with fixed width cap so fallback f32 path also has stable shape.
        self_info = ta.build_block_mask_info(code, code, window_size)
        use_sp = os.environ.get("LBVA_TPU_USE_SPLASH", "1") == "1"
        skey = ("self", splash_arrs["static_key"] if use_sp else self_info.static_key, str(device), use_sp)
        if skey in TpuDfAttnFunc._mask_cache:
            dm = TpuDfAttnFunc._mask_cache[skey]
            if use_sp:
                dm.q_codes.copy_(code.to(dtype=torch.int32))
                dm.window.copy_(self_info.window.to(dtype=torch.int32))
                dm.splash.update_inplace(dm.q_codes, dm.window, splash_arrs)
            else:
                dm.update_inplace(self_info, splash_arrs=None)
        else:
            dm = DeviceMask(self_info, device, splash_arrs=splash_arrs)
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
            TpuDfAttnFunc._mask_cache[ckey] = cdm
        TpuDfAttnFunc.cross_mask = cdm


def _text_block(n):
    for b in (512, 256, 128):
        if n % b == 0:
            return b
    raise ValueError(f"text length {n} must be a multiple of 128")
