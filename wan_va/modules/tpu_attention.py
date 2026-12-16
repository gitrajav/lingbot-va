# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
"""Diffusion-Forcing block-causal attention for TPU (block-sparse Pallas kernel).

This module is pure torch on CPU at import time. It builds the per-token ids of
FlexAttnFunc.init_mask, the dense reference masks, and the runtime block
metadata the TPU kernel consumes. The Pallas kernel itself lives in
tpu_attention_kernel.py and is imported lazily.

Mask semantics (identical to FlexAttnFunc._get_mask_mod / _get_cross_mask_mod):
  self:  seq_q == seq_kv, seq_q >= 0, seq_kv >= 0, |frame_q - frame_kv| <= window, and one of
         clean->clean (noise 1->1) frame_kv <= frame_q
         noisy->clean (noise 0->1) frame_kv <  frame_q
         noisy->noisy (noise 0->0) frame_kv == frame_q
  cross: seq_q == text_seq_kv, seq_q >= 0, text_seq_kv >= 0

Block metadata is computed per step from the runtime ids, so changing
(chunk_size, window_size) only changes small int32 tensors. The kernel is
recompiled only when the padded length or the grid width bucket changes.
"""
import math

import torch
import torch.nn.functional as F

# Kernel tile sizes (tokens). Both must divide the padded sequence length.
SPLASH_BLOCK_Q = 512
SPLASH_BLOCK_KV = 512
SPLASH_BLOCK_Q_DKV = 512
SPLASH_BLOCK_KV_DKV = 512
# Sequence padding multiple used by the model on the TPU path.
ALIGN = 512
# Grid width (number of kv blocks visited per q block) is rounded up to this
# multiple so the number of distinct kernel compiles per shape stays small.
GRID_WIDTH_MULTIPLE = 4

TEXT_LEN = 512

# Packed per-token code: bit 0 noise, bits 1..19 frame+1, bits 20..30 seq+1. 0 means padding.
_FRAME_BITS = 19
_SEQ_SHIFT = 1 + _FRAME_BITS
_MAX_FRAME = (1 << _FRAME_BITS) - 2
_MAX_SEQ = (1 << (31 - _SEQ_SHIFT)) - 2


def build_mask_ids(latent_shape, action_shape, padded_length, chunk_size, patch_size):
    """Per-token (seq_ids, frame_ids, noise_ids, text_seq_ids) exactly as FlexAttnFunc.init_mask."""
    B, _, L_F, L_H, L_W = latent_shape
    _, _, A_F, A_H, A_W = action_shape
    latent_seq_id = torch.arange(B)[:, None, None, None].expand(
        -1, L_F // patch_size[0], L_H // patch_size[1], L_W // patch_size[2]).flatten()
    action_seq_id = torch.arange(B)[:, None, None, None].expand(-1, A_F, A_H, A_W).flatten()
    seq_ids = torch.cat([latent_seq_id] * 2 + [action_seq_id] * 2)
    latent_frame_id = torch.arange(L_F)[None, :, None, None].expand(
        B, -1, L_H // patch_size[1], L_W // patch_size[2])[None].flatten()
    action_frame_id = torch.arange(A_F)[None, :, None, None].expand(B, -1, A_H, A_W)[None].flatten()
    frame_ids = torch.cat([latent_frame_id // chunk_size * 2] * 2 + [action_frame_id // chunk_size * 2 + 1] * 2)
    noise_ids = torch.cat([
        torch.zeros_like(latent_frame_id), torch.ones_like(latent_frame_id),
        torch.zeros_like(action_frame_id), torch.ones_like(action_frame_id),
    ])
    seq_ids = F.pad(seq_ids, (0, padded_length), value=-1).long()
    frame_ids = F.pad(frame_ids, (0, padded_length), value=-1).long()
    noise_ids = F.pad(noise_ids, (0, padded_length), value=-1).long()
    text_seq_ids = torch.arange(B)[:, None].expand(-1, TEXT_LEN).flatten().long()
    return seq_ids, frame_ids, noise_ids, text_seq_ids


def _pair_self(sq, fq, nq, sk, fk, nk, window_size):
    """Elementwise self mask predicate on broadcastable id tensors."""
    c2c = (nq == 1) & (nk == 1) & (fk <= fq)
    n2c = (nq == 0) & (nk == 1) & (fk < fq)
    n2n = (nq == 0) & (nk == 0) & (fk == fq)
    return (c2c | n2c | n2n) & (sq == sk) & (sq >= 0) & (sk >= 0) & ((fq - fk).abs() <= window_size)


def dense_self_mask(seq_ids, frame_ids, noise_ids, window_size):
    """bool[L, L] (q rows, kv cols) self-attention mask."""
    s, f, n = seq_ids.long().cpu(), frame_ids.long().cpu(), noise_ids.long().cpu()
    return _pair_self(s[:, None], f[:, None], n[:, None], s[None, :], f[None, :], n[None, :], int(window_size))


def dense_cross_mask(seq_ids, text_seq_ids):
    """bool[L, Lt] cross-attention mask (q tokens vs text tokens)."""
    s, t = seq_ids.long().cpu(), text_seq_ids.long().cpu()
    return (s[:, None] == t[None, :]) & (s[:, None] >= 0) & (t[None, :] >= 0)


def encode_codes(seq_ids, frame_ids=None, noise_ids=None):
    """Pack ids into one int32 per token (0 = padding). frame/noise None encodes a text (cross kv) side."""
    s = seq_ids.long().cpu()
    valid = s >= 0
    if frame_ids is None:
        f = torch.zeros_like(s)
        n = torch.zeros_like(s)
    else:
        f, n = frame_ids.long().cpu(), noise_ids.long().cpu()
        if valid.any():
            fv, nv = f[valid], n[valid]
            if fv.min() < 0 or fv.max() > _MAX_FRAME or not bool(((nv == 0) | (nv == 1)).all()):
                raise ValueError("valid tokens need 0 <= frame_id <= %d and noise_id in {0,1}" % _MAX_FRAME)
    if valid.any() and s.max() > _MAX_SEQ:
        raise ValueError("seq_id > %d not encodable" % _MAX_SEQ)
    code = ((s + 1) << _SEQ_SHIFT) | ((f + 1) << 1) | n
    return torch.where(valid, code, torch.zeros_like(code)).to(torch.int32)


def decode_codes(code):
    code = code.long()
    seq = (code >> _SEQ_SHIFT) - 1
    frame = ((code >> 1) & ((1 << _FRAME_BITS) - 1)) - 1
    noise = code & 1
    return seq, frame, noise


def _block_tuples(code, block):
    """Unique codes per block: int64[num_blocks, U] padded with -1."""
    nb = code.numel() // block
    blocks = code.long().view(nb, block)
    uniq = [torch.unique(b) for b in blocks]
    u = max(x.numel() for x in uniq)
    out = torch.full((nb, u), -1, dtype=torch.long)
    for i, x in enumerate(uniq):
        out[i, :x.numel()] = x
    return out


def _classify(q_code, kv_code, bq, bkv, window_size, cross):
    """int8[nq, nkv]: 0 empty, 1 partial, 2 full, from the exact element predicate on unique codes."""
    tq, tk = _block_tuples(q_code, bq), _block_tuples(kv_code, bkv)
    pq, pk = tq >= 0, tk >= 0
    sq, fq, nq = decode_codes(tq.clamp_min(0))
    sk, fk, nk = decode_codes(tk.clamp_min(0))
    A = lambda x: x[:, None, :, None]  # noqa: E731
    Bk = lambda x: x[None, :, None, :]  # noqa: E731
    if cross:
        m = (A(sq) == Bk(sk)) & (A(sq) >= 0) & (Bk(sk) >= 0)
    else:
        m = _pair_self(A(sq), A(fq), A(nq), Bk(sk), Bk(fk), Bk(nk), int(window_size))
    present = A(pq) & Bk(pk)
    any_ = (m & present).flatten(2).any(-1)
    all_ = (m | ~present).flatten(2).all(-1)
    kind = torch.where(all_, 2, torch.where(any_, 1, 0)).to(torch.int8)
    return kind


def _compact(kind, multiple):
    """Per row, list of nonzero column indices padded to a static width.

    Returns (idx int32[R, W], knd int32[R, W]). Padding repeats the last valid index with kind 0
    so the kernel neither refetches nor computes.
    """
    R, C = kind.shape
    nnz = (kind > 0).sum(1)
    w = max(int(nnz.max().item()) if R else 0, 1)
    # Power of two buckets (at least `multiple`) bound distinct kernel shapes to about log2(C) per length.
    w = min(C, max(multiple, 1 << (w - 1).bit_length()))
    idx = torch.zeros(R, w, dtype=torch.int32)
    knd = torch.zeros(R, w, dtype=torch.int32)
    for r in range(R):
        cols = torch.nonzero(kind[r] > 0).flatten()
        k = cols.numel()
        if k:
            idx[r, :k] = cols.to(torch.int32)
            knd[r, :k] = kind[r, cols].to(torch.int32)
            idx[r, k:] = int(cols[-1])
    return idx, knd


class BlockMaskInfo:
    """Runtime metadata for one attention mask (CPU tensors; move with .to(device))."""

    def __init__(self, q_code, kv_code, window, kind, fwd_idx, fwd_kind, dkv_idx, dkv_kind, bq, bkv, cross):
        self.q_code, self.kv_code, self.window = q_code, kv_code, window
        self.kind = kind
        self.fwd_idx, self.fwd_kind = fwd_idx, fwd_kind
        self.dkv_idx, self.dkv_kind = dkv_idx, dkv_kind
        self.bq, self.bkv, self.cross = bq, bkv, cross

    @property
    def static_key(self):
        """Everything that forces a kernel recompile."""
        return (self.q_code.numel(), self.kv_code.numel(), self.bq, self.bkv, self.cross,
                self.fwd_idx.shape[1], self.dkv_idx.shape[1])

    def tensors(self, device):
        return tuple(t.to(device) for t in (self.q_code, self.kv_code, self.window, self.fwd_idx,
                                            self.fwd_kind, self.dkv_idx, self.dkv_kind))


def build_block_mask_info(q_code, kv_code, window_size=0, cross=False,
                          bq=SPLASH_BLOCK_Q, bkv=SPLASH_BLOCK_KV, multiple=GRID_WIDTH_MULTIPLE):
    if q_code.numel() % bq or kv_code.numel() % bkv:
        raise ValueError(f"lengths {q_code.numel()}, {kv_code.numel()} must be multiples of {bq}, {bkv}")
    kind = _classify(q_code, kv_code, bq, bkv, window_size, cross)
    fwd_idx, fwd_kind = _compact(kind, multiple)
    dkv_idx, dkv_kind = _compact(kind.t().contiguous(), multiple)
    window = torch.tensor([int(window_size)], dtype=torch.int32)
    return BlockMaskInfo(q_code, kv_code, window, kind, fwd_idx, fwd_kind, dkv_idx, dkv_kind, bq, bkv, cross)


_SPLASH_CAPS_CACHE = {}


def splash_caps_for_shape(latent_shape, action_shape, padded_length, patch_size,
                          bq=SPLASH_BLOCK_Q, bkv=SPLASH_BLOCK_KV):
    """Cached upper-bound (w_fwd, w_dkv, p_cap) invariant across chunk_size in 1..4, window in 0..64."""
    key = (tuple(latent_shape), tuple(action_shape), int(padded_length), tuple(patch_size), int(bq), int(bkv))
    if key in _SPLASH_CAPS_CACHE:
        return _SPLASH_CAPS_CACHE[key]
    max_wf, max_wd, max_p = 1, 1, 1
    for ch in (1, 2, 3, 4):
        seq, frame, noise, _ = build_mask_ids(latent_shape, action_shape, padded_length, ch, patch_size)
        code = encode_codes(seq, frame, noise)
        tq = _block_tuples(code, bq)
        tk = tq if bq == bkv else _block_tuples(code, bkv)
        pq, pk = tq >= 0, tk >= 0
        sq, fq, nq_c = decode_codes(tq.clamp_min(0))
        sk, fk, nk_c = decode_codes(tk.clamp_min(0))
        A = lambda x: x[:, None, :, None]  # noqa: E731
        Bk = lambda x: x[None, :, None, :]  # noqa: E731
        base = (((A(nq_c) == 1) & (Bk(nk_c) == 1) & (Bk(fk) <= A(fq)))
                | ((A(nq_c) == 0) & (Bk(nk_c) == 1) & (Bk(fk) < A(fq)))
                | ((A(nq_c) == 0) & (Bk(nk_c) == 0) & (Bk(fk) == A(fq)))) & (A(sq) == Bk(sk)) & (A(sq) >= 0) & (Bk(sk) >= 0)
        df = (A(fq) - Bk(fk)).abs()
        present = A(pq) & Bk(pk)
        pad_blks = [b for b in range(tq.shape[0]) if (code[b * bq:(b + 1) * bq] == 0).any()] if padded_length > 0 else []
        # Smaller windows convert full blocks into partial blocks; sweep representative windows to bound p_cap.
        for win in (4, 8, 12, 16, 20, 24, 32, 48, 64):
            m = base & (df <= win)
            any_ = (m & present).flatten(2).any(-1)
            all_ = (m | ~present).flatten(2).all(-1)
            kind = torch.where(all_, 2, torch.where(any_, 1, 0)).to(torch.int8)
            for b in pad_blks:
                if int(kind[b, b]) == 0:
                    kind[b, b] = 1
            if win == 64:
                max_wf = max(max_wf, int((kind > 0).sum(1).max().item()))
                max_wd = max(max_wd, int((kind > 0).sum(0).max().item()))
            max_p = max(max_p, int((kind == 1).sum().item()))
    nq, C = kind.shape
    w_fwd = min(C, max(4, ((max_wf + 3) // 4) * 4))
    w_dkv = min(nq, max(4, ((max_wd + 3) // 4) * 4))
    p_cap = max(32, ((max_p + 127) // 128) * 128)
    _SPLASH_CAPS_CACHE[key] = (w_fwd, w_dkv, p_cap)
    return _SPLASH_CAPS_CACHE[key]


def build_splash_mask_arrays(q_code, window_size, bq=SPLASH_BLOCK_Q, bkv=SPLASH_BLOCK_KV,
                             w_fwd=None, w_dkv=None, p_cap=None):
    """Build compact shrunk Splash Attention MaskInfo metadata arrays on CPU (no partial block materialization).

    Returns dict with int32 tensors:
      fwd_data_next, fwd_block_mask, fwd_mask_next: [1, nq, w_fwd]
      dkv_data_next, dkv_block_mask, dkv_mask_next: [1, w_dkv, nkv]
      p_qi, p_kvi: [p_cap] (coordinates of partial blocks to materialize on TPU)
      static_key: (L, bq, bkv, w_fwd, w_dkv, p_cap)
    """
    L = q_code.numel()
    if L % bq or L % bkv:
        raise ValueError(f"length {L} must be a multiple of {bq}, {bkv}")
    kind = _classify(q_code, q_code, bq, bkv, window_size, False)
    nq, nkv = kind.shape
    # Ensure every padding block has a diagonal partial entry so Splash softmax never divides by 0;
    # padding outputs and grads are masked to exact 0.0 outside the kernel.
    if (q_code == 0).any():
        for b in range(nq):
            if (q_code[b * bq:(b + 1) * bq] == 0).any() and int(kind[b, b]) == 0:
                kind[b, b] = 1

    kind_np = kind.numpy()
    p_coords = torch.nonzero(kind == 1, as_tuple=False)
    n_part = int(p_coords.shape[0])
    coord_to_pid = {}
    for pid in range(n_part):
        coord_to_pid[(int(p_coords[pid, 0]), int(p_coords[pid, 1]))] = pid

    wf_need = max(int((kind_np > 0).sum(1).max()), 1)
    wd_need = max(int((kind_np > 0).sum(0).max()), 1)
    if w_fwd is None or wf_need > w_fwd:
        w_fwd = min(nkv, max(4, 1 << (wf_need - 1).bit_length()))
    if w_dkv is None or wd_need > w_dkv:
        w_dkv = min(nq, max(4, 1 << (wd_need - 1).bit_length()))
    if p_cap is None or n_part > p_cap:
        p_cap = max(32, 1 << (max(n_part, 1) - 1).bit_length())

    p_qi = torch.zeros(p_cap, dtype=torch.int32)
    p_kvi = torch.zeros(p_cap, dtype=torch.int32)
    if n_part > 0:
        p_qi[:n_part] = p_coords[:, 0].to(torch.int32)
        p_kvi[:n_part] = p_coords[:, 1].to(torch.int32)

    fwd_bm = torch.zeros((1, nq, w_fwd), dtype=torch.int32)
    fwd_dn = torch.zeros((1, nq, w_fwd), dtype=torch.int32)
    fwd_mn = torch.zeros((1, nq, w_fwd), dtype=torch.int32)
    last_pid = 0
    for r in range(nq):
        cols = [int(c) for c in torch.nonzero(kind[r] > 0).flatten().tolist()]
        k = len(cols)
        if k == 0:
            fwd_dn[0, r, :] = 0
            fwd_mn[0, r, :] = last_pid
            continue
        # Walk backwards so non-partial slots prefetch the next upcoming partial block in this row.
        row_pids = [coord_to_pid.get((r, c), -1) for c in cols]
        next_pid = last_pid
        for j in range(k - 1, -1, -1):
            if row_pids[j] >= 0:
                next_pid = row_pids[j]
            fwd_mn[0, r, j] = next_pid
        if k < w_fwd:
            fwd_mn[0, r, k:] = fwd_mn[0, r, k - 1]
        for pid in row_pids:
            if pid >= 0:
                last_pid = pid
        for j, c in enumerate(cols):
            fwd_bm[0, r, j] = int(kind_np[r, c])
            fwd_dn[0, r, j] = c
        if k < w_fwd:
            fwd_dn[0, r, k:] = cols[-1]

    dkv_bm = torch.zeros((1, w_dkv, nkv), dtype=torch.int32)
    dkv_dn = torch.zeros((1, w_dkv, nkv), dtype=torch.int32)
    dkv_mn = torch.zeros((1, w_dkv, nkv), dtype=torch.int32)
    last_pid = 0
    for c in range(nkv):
        rows = [int(r) for r in torch.nonzero(kind[:, c] > 0).flatten().tolist()]
        k = len(rows)
        if k == 0:
            dkv_dn[0, :, c] = 0
            dkv_mn[0, :, c] = last_pid
            continue
        col_pids = [coord_to_pid.get((r, c), -1) for r in rows]
        next_pid = last_pid
        for j in range(k - 1, -1, -1):
            if col_pids[j] >= 0:
                next_pid = col_pids[j]
            dkv_mn[0, j, c] = next_pid
        if k < w_dkv:
            dkv_mn[0, k:, c] = dkv_mn[0, k - 1, c]
        for pid in col_pids:
            if pid >= 0:
                last_pid = pid
        for j, r in enumerate(rows):
            dkv_bm[0, j, c] = int(kind_np[r, c])
            dkv_dn[0, j, c] = r
        if k < w_dkv:
            dkv_dn[0, k:, c] = rows[-1]

    return {
        "fwd_data_next": fwd_dn, "fwd_block_mask": fwd_bm, "fwd_mask_next": fwd_mn,
        "dkv_data_next": dkv_dn, "dkv_block_mask": dkv_bm, "dkv_mask_next": dkv_mn,
        "p_qi": p_qi, "p_kvi": p_kvi, "bq": bq, "bkv": bkv,
        "static_key": (L, bq, bkv, w_fwd, w_dkv, p_cap),
    }


def kernel_dense_self_mask(seq_ids, frame_ids, noise_ids, window_size, block_q=SPLASH_BLOCK_Q,
                           block_kv=SPLASH_BLOCK_KV):
    """Dense bool[L, L] reconstructed from the kernel's own metadata and in-kernel predicate.

    Full blocks are all True, empty or unvisited blocks all False, partial blocks use the predicate
    on decoded codes, mirroring exactly what the kernel computes. L must be a multiple of the blocks.
    """
    code = encode_codes(seq_ids, frame_ids, noise_ids)
    info = build_block_mask_info(code, code, window_size, False, block_q, block_kv)
    return _reconstruct(info)


def kernel_dense_cross_mask(seq_ids, text_seq_ids, block_q=SPLASH_BLOCK_Q, block_kv=TEXT_LEN):
    info = build_block_mask_info(encode_codes(seq_ids), encode_codes(text_seq_ids), 0, True, block_q, block_kv)
    return _reconstruct(info)


def kernel_predicate(qc, kc, window, cross):
    """The in-kernel element predicate written on packed codes (mirrors tpu_attention_kernel)."""
    sq, fq, nq = decode_codes(qc)
    sk, fk, nk = decode_codes(kc)
    valid = (qc != 0) & (kc != 0)
    if cross:
        return valid & (sq == sk)
    return valid & _pair_self(sq, fq, nq, sk, fk, nk, window)


def _reconstruct(info):
    Lq, Lk = info.q_code.numel(), info.kv_code.numel()
    out = torch.zeros(Lq, Lk, dtype=torch.bool)
    qc, kc, w = info.q_code.long(), info.kv_code.long(), int(info.window[0])
    for i in range(info.fwd_idx.shape[0]):
        seen = set()
        for j in range(info.fwd_idx.shape[1]):
            kb, kd = int(info.fwd_idx[i, j]), int(info.fwd_kind[i, j])
            if kd == 0 or kb in seen:
                continue
            seen.add(kb)
            rs, cs = slice(i * info.bq, (i + 1) * info.bq), slice(kb * info.bkv, (kb + 1) * info.bkv)
            if kd == 2:
                out[rs, cs] = True
            else:
                out[rs, cs] = kernel_predicate(qc[rs, None], kc[None, cs], w, info.cross)
    return out
