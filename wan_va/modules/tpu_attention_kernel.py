# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
"""Block-sparse Pallas TPU attention for the Diffusion-Forcing mask (forward, dq, dkv).

The kernel follows the jax splash attention structure but takes its block
schedule and per-token mask codes as runtime arrays (see tpu_attention.py), so
a new (chunk_size, window_size) or a new pack layout does not recompile.

Layouts per call (single sequence, B == 1 as in upstream FlexAttnFunc):
  q, k, v: [H, L, D]; codes: int32 [L] (0 = padding); sched: int32 [nblk, W] = idx * 4 + kind,
  kind 0 skip, 1 partial (apply mask), 2 full (no mask).
Padding query rows produce output 0, lse = +BIG and zero gradients.
"""
import functools
import math

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

NUM_LANES = 128
NUM_SUBLANES = 8
MASK_VALUE = -0.7 * float(jnp.finfo(jnp.float32).max)
BIG_LSE = 1e30
_FRAME_MASK = (1 << 19) - 1
_SEQ_SHIFT = 20
NT = (((1,), (1,)), ((), ()))
NN = (((1,), (0,)), ((), ()))


def _dot(a, b, dims, precise):
    """a @ b with f32 accumulation. b is an input operand (bf16 or f32); a may be an f32 intermediate.

    f32 inputs use HIGHEST precision. For bf16 b and f32 a, precise=True splits a into hi + lo bf16
    terms (two MXU passes), keeping about 16 mantissa bits of P / dS instead of 8.
    """
    f32 = jnp.float32
    if b.dtype == f32:
        return lax.dot_general(a.astype(f32), b, dims, precision=lax.Precision.HIGHEST, preferred_element_type=f32)
    if a.dtype != f32 or not precise:
        return lax.dot_general(a.astype(b.dtype), b, dims, preferred_element_type=f32)
    hi = a.astype(b.dtype)
    lo = (a - hi.astype(f32)).astype(b.dtype)
    return (lax.dot_general(hi, b, dims, preferred_element_type=f32)
            + lax.dot_general(lo, b, dims, preferred_element_type=f32))


def _predicate(qc, kc, win, cross):
    """qc, kc: int32 arrays of equal shape holding packed codes."""
    sq = qc >> _SEQ_SHIFT
    sk = kc >> _SEQ_SHIFT
    ok = (sq > 0) & (sq == sk)
    if cross:
        return ok
    d = ((qc >> 1) & _FRAME_MASK) - ((kc >> 1) & _FRAME_MASK)
    nq = qc & 1
    nk = kc & 1
    c2c = (nq == 1) & (nk == 1) & (d >= 0)
    n2c = (nq == 0) & (nk == 1) & (d > 0)
    n2n = (nq == 0) & (nk == 0) & (d == 0)
    return ok & (c2c | n2c | n2n) & (jnp.abs(d) <= win)


def _fwd_kernel(sched_ref, win_ref, q_ref, k_ref, v_ref, qc_ref, kc_ref, o_ref, lse_ref,
                m_sc, l_sc, acc_sc, *, width, bq, bkv, scale, cross, precise):
    i, j = pl.program_id(1), pl.program_id(2)

    @pl.when(j == 0)
    def _init():
        m_sc[...] = jnp.full_like(m_sc, MASK_VALUE)
        l_sc[...] = jnp.zeros_like(l_sc)
        acc_sc[...] = jnp.zeros_like(acc_sc)

    kind = sched_ref[i, j] & 3

    def compute(masked):
        q = q_ref[...]
        k = k_ref[...]
        v = v_ref[...]
        s = _dot(q, k, NT, precise) * scale
        mask = None
        if masked:
            qc = jnp.tile(qc_ref[...], (1, bkv // NUM_LANES))
            kc = jnp.broadcast_to(kc_ref[:1, :], (bq, bkv))
            mask = _predicate(qc, kc, win_ref[0], cross)
            s = jnp.where(mask, s, MASK_VALUE)
        m_prev = m_sc[...]
        m_next = jnp.maximum(m_prev, s.max(axis=-1, keepdims=True))
        p = jnp.exp(s - jnp.tile(m_next, (1, bkv // NUM_LANES)))
        if mask is not None:
            p = jnp.where(mask, p, 0.0)
        alpha = jnp.exp(m_prev - m_next)
        l_sc[...] = alpha * l_sc[...] + p.sum(axis=-1, keepdims=True)
        m_sc[...] = m_next
        pv = _dot(p, v, NN, precise)
        acc_sc[...] = alpha[:, :1] * acc_sc[...] + pv

    pl.when(kind == 2)(functools.partial(compute, False))
    pl.when(kind == 1)(functools.partial(compute, True))

    @pl.when(j == width - 1)
    def _end():
        valid = qc_ref[...] != 0
        l = l_sc[...]
        good = valid & (l > 0)
        inv = jnp.where(good, 1.0 / jnp.where(good, l, 1.0), 0.0)
        o_ref[...] = (acc_sc[...] * inv[:, :1]).astype(o_ref.dtype)
        lse_ref[...] = jnp.where(good, jnp.log(jnp.where(good, l, 1.0)) + m_sc[...], BIG_LSE)


def _dq_kernel(sched_ref, win_ref, q_ref, k_ref, v_ref, qc_ref, kc_ref, lse_ref, di_ref, do_ref,
               dq_ref, dq_sc, *, width, bq, bkv, scale, cross, precise):
    i, j = pl.program_id(1), pl.program_id(2)

    @pl.when(j == 0)
    def _init():
        dq_sc[...] = jnp.zeros_like(dq_sc)

    kind = sched_ref[i, j] & 3

    def compute(masked):
        q = q_ref[...]
        k = k_ref[...]
        v = v_ref[...]
        do = do_ref[...]
        s = _dot(q, k, NT, precise) * scale
        mask = None
        if masked:
            qc = jnp.tile(qc_ref[...], (1, bkv // NUM_LANES))
            kc = jnp.broadcast_to(kc_ref[:1, :], (bq, bkv))
            mask = _predicate(qc, kc, win_ref[0], cross)
            s = jnp.where(mask, s, MASK_VALUE)
        lse = jnp.tile(lse_ref[...], (1, bkv // NUM_LANES))
        di = jnp.tile(di_ref[...], (1, bkv // NUM_LANES))
        p = jnp.exp(s - lse)
        if mask is not None:
            p = jnp.where(mask, p, 0.0)
        dp = _dot(do, v, NT, precise)
        ds = p * (dp - di)
        dq_sc[...] += _dot(ds, k, NN, precise)

    pl.when(kind == 2)(functools.partial(compute, False))
    pl.when(kind == 1)(functools.partial(compute, True))

    @pl.when(j == width - 1)
    def _end():
        dq_ref[...] = (dq_sc[...] * scale).astype(dq_ref.dtype)


def _dkv_kernel(sched_ref, win_ref, q_ref, k_ref, v_ref, qc_ref, kc_ref, lse_ref, di_ref, do_ref,
                dk_ref, dv_ref, dk_sc, dv_sc, *, width, bq, bkv, scale, cross, precise):
    kb, j = pl.program_id(0), pl.program_id(2)

    @pl.when(j == 0)
    def _init():
        dk_sc[...] = jnp.zeros_like(dk_sc)
        dv_sc[...] = jnp.zeros_like(dv_sc)

    kind = sched_ref[kb, j] & 3

    def compute(masked):
        q = q_ref[...]
        k = k_ref[...]
        v = v_ref[...]
        do = do_ref[...]
        st = _dot(k, q, NT, precise) * scale  # [bkv, bq]
        mask = None
        if masked:
            kc = jnp.tile(kc_ref[...], (1, bq // NUM_LANES))
            qc = jnp.broadcast_to(qc_ref[:1, :], (bkv, bq))
            mask = _predicate(qc, kc, win_ref[0], cross)
            st = jnp.where(mask, st, MASK_VALUE)
        lse = jnp.broadcast_to(lse_ref[:1, :], (bkv, bq))
        di = jnp.broadcast_to(di_ref[:1, :], (bkv, bq))
        pt = jnp.exp(st - lse)
        if mask is not None:
            pt = jnp.where(mask, pt, 0.0)
        dv_sc[...] += _dot(pt, do, NN, precise)
        dpt = _dot(v, do, NT, precise)
        dst = pt * (dpt - di)
        dk_sc[...] += _dot(dst, q, NN, precise)

    pl.when(kind == 2)(functools.partial(compute, False))
    pl.when(kind == 1)(functools.partial(compute, True))

    @pl.when(j == width - 1)
    def _end():
        dk_ref[...] = (dk_sc[...] * scale).astype(dk_ref.dtype)
        dv_ref[...] = dv_sc[...].astype(dv_ref.dtype)


def _col(codes, n=NUM_LANES):
    return jnp.broadcast_to(codes[:, None], (codes.shape[0], n))


def _row(codes, n=NUM_SUBLANES):
    return jnp.broadcast_to(codes[None, :], (n, codes.shape[0]))


def attention_fwd(q, k, v, q_codes, kv_codes, sched, window, *, bq, bkv, cross, scale=None,
                  precise=True, interpret=False):
    """Returns (out [H, Lq, D] in q.dtype, lse [H, Lq] f32)."""
    H, Lq, D = q.shape
    Dv = v.shape[-1]
    nq, width = sched.shape
    scale = 1.0 / math.sqrt(D) if scale is None else scale
    kern = functools.partial(_fwd_kernel, width=width, bq=bq, bkv=bkv, scale=scale, cross=cross,
                             precise=precise)

    def kv_map(h, i, j, s_ref, w_ref):
        return h, s_ref[i, j] >> 2, 0

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(H, nq, width),
        in_specs=[
            pl.BlockSpec((None, bq, D), lambda h, i, j, *_: (h, i, 0)),
            pl.BlockSpec((None, bkv, D), kv_map),
            pl.BlockSpec((None, bkv, Dv), kv_map),
            pl.BlockSpec((bq, NUM_LANES), lambda h, i, j, *_: (i, 0)),
            pl.BlockSpec((NUM_SUBLANES, bkv), lambda h, i, j, s_ref, w_ref: (0, s_ref[i, j] >> 2)),
        ],
        out_specs=[
            pl.BlockSpec((None, bq, Dv), lambda h, i, j, *_: (h, i, 0)),
            pl.BlockSpec((None, bq, NUM_LANES), lambda h, i, j, *_: (h, i, 0)),
        ],
        scratch_shapes=[pltpu.VMEM((bq, NUM_LANES), jnp.float32), pltpu.VMEM((bq, NUM_LANES), jnp.float32),
                        pltpu.VMEM((bq, Dv), jnp.float32)],
    )
    out, lse = pl.pallas_call(
        kern,
        grid_spec=grid_spec,
        out_shape=[jax.ShapeDtypeStruct((H, Lq, Dv), q.dtype),
                   jax.ShapeDtypeStruct((H, Lq, NUM_LANES), jnp.float32)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary", "arbitrary")),
        interpret=interpret,
        name="lbva_df_attn_fwd",
    )(sched, window, q, k, v, _col(q_codes), _row(kv_codes))
    return out, lse[..., 0]


def attention_bwd(q, k, v, out, lse, do, q_codes, kv_codes, sched, sched_t, window, *, bq, bkv, cross,
                  scale=None, precise=True, interpret=False):
    """Returns (dq, dk, dv) using separate dq and dkv kernels (no fused dq partials)."""
    H, Lq, D = q.shape
    Lk = k.shape[1]
    Dv = v.shape[-1]
    nq, width = sched.shape
    nkv, width_t = sched_t.shape
    scale = 1.0 / math.sqrt(D) if scale is None else scale
    di = jnp.einsum("hsd,hsd->hs", out.astype(jnp.float32), do.astype(jnp.float32))
    do = do.astype(q.dtype)

    def kv_map(h, i, j, s_ref, w_ref):
        return h, s_ref[i, j] >> 2, 0

    dq = pl.pallas_call(
        functools.partial(_dq_kernel, width=width, bq=bq, bkv=bkv, scale=scale, cross=cross, precise=precise),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(H, nq, width),
            in_specs=[
                pl.BlockSpec((None, bq, D), lambda h, i, j, *_: (h, i, 0)),
                pl.BlockSpec((None, bkv, D), kv_map),
                pl.BlockSpec((None, bkv, Dv), kv_map),
                pl.BlockSpec((bq, NUM_LANES), lambda h, i, j, *_: (i, 0)),
                pl.BlockSpec((NUM_SUBLANES, bkv), lambda h, i, j, s_ref, w_ref: (0, s_ref[i, j] >> 2)),
                pl.BlockSpec((None, bq, NUM_LANES), lambda h, i, j, *_: (h, i, 0)),
                pl.BlockSpec((None, bq, NUM_LANES), lambda h, i, j, *_: (h, i, 0)),
                pl.BlockSpec((None, bq, Dv), lambda h, i, j, *_: (h, i, 0)),
            ],
            out_specs=pl.BlockSpec((None, bq, D), lambda h, i, j, *_: (h, i, 0)),
            scratch_shapes=[pltpu.VMEM((bq, D), jnp.float32)],
        ),
        out_shape=jax.ShapeDtypeStruct((H, Lq, D), q.dtype),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary", "arbitrary")),
        interpret=interpret,
        name="lbva_df_attn_dq",
    )(sched, window, q, k, v, _col(q_codes), _row(kv_codes),
      jnp.broadcast_to(lse[..., None], (H, Lq, NUM_LANES)), jnp.broadcast_to(di[..., None], (H, Lq, NUM_LANES)), do)

    def q_map(kb, h, j, s_ref, w_ref):
        return h, s_ref[kb, j] >> 2, 0

    def qrow_map(kb, h, j, s_ref, w_ref):
        return h, 0, s_ref[kb, j] >> 2

    dk, dv = pl.pallas_call(
        functools.partial(_dkv_kernel, width=width_t, bq=bq, bkv=bkv, scale=scale, cross=cross, precise=precise),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(nkv, H, width_t),
            in_specs=[
                pl.BlockSpec((None, bq, D), q_map),
                pl.BlockSpec((None, bkv, D), lambda kb, h, j, *_: (h, kb, 0)),
                pl.BlockSpec((None, bkv, Dv), lambda kb, h, j, *_: (h, kb, 0)),
                pl.BlockSpec((NUM_SUBLANES, bq), lambda kb, h, j, s_ref, w_ref: (0, s_ref[kb, j] >> 2)),
                pl.BlockSpec((bkv, NUM_LANES), lambda kb, h, j, *_: (kb, 0)),
                pl.BlockSpec((None, NUM_SUBLANES, bq), qrow_map),
                pl.BlockSpec((None, NUM_SUBLANES, bq), qrow_map),
                pl.BlockSpec((None, bq, Dv), q_map),
            ],
            out_specs=[pl.BlockSpec((None, bkv, D), lambda kb, h, j, *_: (h, kb, 0)),
                       pl.BlockSpec((None, bkv, Dv), lambda kb, h, j, *_: (h, kb, 0))],
            scratch_shapes=[pltpu.VMEM((bkv, D), jnp.float32), pltpu.VMEM((bkv, Dv), jnp.float32)],
        ),
        out_shape=[jax.ShapeDtypeStruct((H, Lk, D), k.dtype), jax.ShapeDtypeStruct((H, Lk, Dv), v.dtype)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel", "arbitrary")),
        interpret=interpret,
        name="lbva_df_attn_dkv",
    )(sched_t, window, q, k, v, _row(q_codes), _col(kv_codes),
      jnp.broadcast_to(lse[:, None, :], (H, NUM_SUBLANES, Lq)),
      jnp.broadcast_to(di[:, None, :], (H, NUM_SUBLANES, Lq)), do)
    return dq, dk, dv


# ------------------------------------------------------------------ JAX Splash-backed bf16 self-attention

def build_partial_masks(q_codes, p_qi, p_kvi, window, *, bq, bkv):
    """Materialize bool[P, bq, bkv] and bool[P, bkv, bq] partial block masks directly on TPU."""
    ar_q = jnp.arange(bq, dtype=jnp.int32)
    ar_kv = jnp.arange(bkv, dtype=jnp.int32)
    win = window[0]

    def _one(qi, kvi):
        q_start = qi * bq
        kv_start = kvi * bkv
        qc = lax.dynamic_slice(q_codes, (q_start,), (bq,))
        kc = lax.dynamic_slice(q_codes, (kv_start,), (bkv,))
        m = _predicate(qc[:, None], kc[None, :], win, False)
        # Padding rows attend only to themselves inside Splash so softmax denominator l > 0 (no NaN);
        # real rows never attend to padding and padding outputs/grads are masked to 0.0 outside Splash.
        is_pad = (qc == 0)[:, None]
        diag = (q_start + ar_q)[:, None] == (kv_start + ar_kv)[None, :]
        return m | (is_pad & diag)

    blocks = jax.vmap(_one)(p_qi, p_kvi)
    return blocks, jnp.swapaxes(blocks, -1, -2)


def splash_self_fwd(q, k, v, q_codes, fwd_dn, fwd_bm, fwd_mn, partial_blocks, *, bq, bkv, scale):
    """BF16 self-attention forward via JAX TPU Splash Attention with exact DF dynamic MaskInfo."""
    import os
    from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel as sak
    from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask_info as sami

    bkvc = int(os.environ.get("LBVA_TPU_SPLASH_BKVC", str(bkv)))
    bkv_dkvc = int(os.environ.get("LBVA_TPU_SPLASH_BKV_DKVC", str(bkv)))
    bs = sak.BlockSizes(
        block_q=bq, block_kv=bkv, block_kv_compute=bkvc,
        block_q_dkv=bq, block_kv_dkv=bkv, block_kv_dkv_compute=bkv_dkvc,
        block_q_dq=bq, block_kv_dq=bkv,
    )
    mi = sami.MaskInfo(
        data_next=fwd_dn, mask_next=fwd_mn, block_mask=fwd_bm,
        partial_mask_blocks=partial_blocks, q_sequence=None,
    )
    q_scaled = (q.astype(jnp.float32) * scale).astype(q.dtype)
    out, (lse,) = sak._splash_attention_forward(
        fwd_mask_info=mi, q=q_scaled, k=k, v=v,
        segment_ids=None, sinks=None, mask_value=sak.DEFAULT_MASK_VALUE,
        is_mqa=False, block_sizes=bs, residual_checkpoint_name=None,
        save_residuals=True, mask_function=None,
    )
    valid = (q_codes != 0)[None, :, None]
    out = jnp.where(valid, out, jnp.zeros_like(out))
    return out, lse


def splash_self_bwd(q, k, v, out, lse, do, q_codes,
                    fwd_dn, fwd_bm, fwd_mn, dkv_dn, dkv_bm, dkv_mn,
                    partial_blocks, partial_blocks_t, *, bq, bkv, scale):
    """BF16 self-attention backward (separate dq + dkv kernels) via JAX TPU Splash Attention."""
    import os
    from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel as sak
    from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask_info as sami

    bkv_dkvc = int(os.environ.get("LBVA_TPU_SPLASH_BKV_DKVC", str(bkv)))
    valid = (q_codes != 0)[None, :, None]
    do_clean = jnp.where(valid, do, jnp.zeros_like(do)).astype(q.dtype)
    out_clean = jnp.where(valid, out, jnp.zeros_like(out))
    q_scaled = (q.astype(jnp.float32) * scale).astype(q.dtype)
    di = jnp.einsum("hsd,hsd->hs", out_clean.astype(jnp.float32), do_clean.astype(jnp.float32))

    dq_mi = sami.MaskInfo(
        data_next=fwd_dn, mask_next=fwd_mn, block_mask=fwd_bm,
        partial_mask_blocks=partial_blocks, q_sequence=None,
    )
    dkv_mi = sami.MaskInfo(
        data_next=dkv_dn, mask_next=dkv_mn, block_mask=dkv_bm,
        partial_mask_blocks=partial_blocks_t, q_sequence=None,
    )
    _, dk, dv = sak._splash_attention_bwd_dkv(
        q=q_scaled, k=k, v=v, segment_ids=None, sinks=None,
        logsumexp=lse, do=do_clean, di=di,
        bq=bq, bkv=bkv, bkv_compute=bkv_dkvc, is_mqa=False,
        mask_info=dkv_mi, mask_value=sak.DEFAULT_MASK_VALUE,
        attn_logits_soft_cap=None, use_fused_bwd_kernel=False,
        q_layout=sak.QKVLayout.HEAD_DIM_MINOR,
        k_layout=sak.QKVLayout.HEAD_DIM_MINOR,
        v_layout=sak.QKVLayout.HEAD_DIM_MINOR,
        mask_function=None, interpret=False,
    )
    dq = sak._splash_attention_bwd_dq(
        q=q_scaled, k=k, v=v, segment_ids=None, sinks=None,
        logsumexp=lse, do=do_clean, di=di,
        bq=bq, bkv=bkv, is_mqa=False,
        mask_info=dq_mi, mask_value=sak.DEFAULT_MASK_VALUE,
        attn_logits_soft_cap=None,
        q_layout=sak.QKVLayout.HEAD_DIM_MINOR,
        k_layout=sak.QKVLayout.HEAD_DIM_MINOR,
        v_layout=sak.QKVLayout.HEAD_DIM_MINOR,
        mask_function=None, interpret=False,
    )
    dq = (dq.astype(jnp.float32) * scale).astype(q.dtype)
    dq = jnp.where(valid, dq, jnp.zeros_like(dq))
    dk = jnp.where(valid, dk, jnp.zeros_like(dk))
    dv = jnp.where(valid, dv, jnp.zeros_like(dv))
    return dq, dk, dv


# ------------------------------------------------------------------ Tokamax Splash-backed bf16 self-attention

def build_tokamax_partial_masks(q_codes, p_qi, p_kvi, window, *, bq, bkv):
    """Materialize int8[P, bq, bkv] and int8[P, bkv, bq] partial block masks directly on TPU."""
    blocks, blocks_t = build_partial_masks(q_codes, p_qi, p_kvi, window, bq=bq, bkv=bkv)
    return blocks.astype(jnp.int8), blocks_t.astype(jnp.int8)


def tokamax_self_fwd(q, k, v, q_codes, fwd_rows, fwd_cols, fwd_bm, fwd_mn, fwd_num_active, partial_blocks, *,
                     bq, bkv, bkv_compute, scale, use_base2_exp=True, use_exp_sched=False):
    """BF16 self-attention forward via vendored Tokamax Splash Attention with 1D dynamic active-block MaskInfo."""
    from .tokamax_splash_attention import base as tbase
    from .tokamax_splash_attention import splash_attention_kernel as tsk
    from .tokamax_splash_attention import splash_attention_mask_info as tsmi

    cfg = tsk.SplashConfig(
        block_q=bq, block_kv=bkv, block_kv_compute=bkv_compute,
        block_q_dkv=bq, block_kv_dkv=bkv, block_kv_dkv_compute=bkv_compute,
        use_fused_bwd_kernel=True,
        use_base2_exp=use_base2_exp,
        dq_reduction_steps=3,
        use_experimental_scheduler=use_exp_sched,
    )
    mi = tsmi.MaskInfo(
        mask_next=fwd_mn, active_rows=fwd_rows, active_cols=fwd_cols,
        block_mask=fwd_bm, num_active_blocks=fwd_num_active,
        partial_mask_blocks=partial_blocks, q_sequence=None, kv_sequence=None,
    )
    q_scaled = (q.astype(jnp.float32) * scale).astype(q.dtype)
    out, stats = tsk._splash_attention_forward(
        mask_info=mi, q=q_scaled, k=k, v=v,
        segment_ids=None, sinks=None, mask_value=tbase.DEFAULT_MASK_VALUE,
        is_mqa=False, config=cfg, save_residuals=True,
        mask_function=None, fwd_mask_sparsity=1.0,
    )
    valid = (q_codes != 0)[None, :, None]
    out = jnp.where(valid, out, jnp.zeros_like(out))
    return out, stats["logsumexp"]


def tokamax_self_bwd(q, k, v, out, lse, do, q_codes,
                     dkv_rows, dkv_cols, dkv_bm, dkv_mn, dkv_num_active, partial_blocks_t, *,
                     bq, bkv, bkv_dkv_compute, scale, use_base2_exp=True, dq_reduction_steps=3, fp32_grads=False):
    """BF16 self-attention fused backward (single-pass dq+dk+dv) via vendored Tokamax Splash Attention."""
    from .tokamax_splash_attention import base as tbase
    from .tokamax_splash_attention import splash_attention_kernel as tsk
    from .tokamax_splash_attention import splash_attention_mask_info as tsmi

    cfg = tsk.SplashConfig(
        block_q=bq, block_kv=bkv, block_kv_compute=bkv_dkv_compute,
        block_q_dkv=bq, block_kv_dkv=bkv, block_kv_dkv_compute=bkv_dkv_compute,
        use_fused_bwd_kernel=True,
        use_base2_exp=use_base2_exp,
        dq_reduction_steps=dq_reduction_steps if dq_reduction_steps > 0 else None,
    )
    valid = (q_codes != 0)[None, :, None]
    do_clean = jnp.where(valid, do, jnp.zeros_like(do)).astype(q.dtype)
    out_clean = jnp.where(valid, out, jnp.zeros_like(out))
    q_scaled = (q.astype(jnp.float32) * scale).astype(q.dtype)
    di = jnp.einsum("hsd,hsd->hs", out_clean.astype(jnp.float32), do_clean.astype(jnp.float32))

    dkv_mi = tsmi.MaskInfo(
        mask_next=dkv_mn, active_rows=dkv_rows, active_cols=dkv_cols,
        block_mask=dkv_bm, num_active_blocks=dkv_num_active,
        partial_mask_blocks=partial_blocks_t, q_sequence=None, kv_sequence=None,
    )
    dq, dk, dv = tsk._splash_attention_bwd_dkv(
        q=q_scaled, k=k, v=v, segment_ids=None,
        logsumexp=lse, do=do_clean, di=di,
        bq=bq, bkv=bkv, bkv_compute=bkv_dkv_compute, is_mqa=False,
        mask_info=dkv_mi, mask_value=tbase.DEFAULT_MASK_VALUE,
        mask_function=None, config=cfg, dkv_mask_sparsity=1.0,
        return_fp32_grads=fp32_grads,
    )
    dq = (dq.astype(jnp.float32) * scale).astype(q.dtype)
    dk = dk.astype(k.dtype)
    dv = dv.astype(v.dtype)
    dq = jnp.where(valid, dq, jnp.zeros_like(dq))
    dk = jnp.where(valid, dk, jnp.zeros_like(dk))
    dv = jnp.where(valid, dv, jnp.zeros_like(dv))
    return dq, dk, dv
