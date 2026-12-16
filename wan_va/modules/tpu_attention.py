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

import numpy as np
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


def _classify_multi_win(q_code, kv_code, bq, bkv, windows, cross):
    """Exact int8[nq, nkv] block classification (0 empty, 1 partial, 2 full) for one or more windows.

    Avoids padding every block to the global max unique-code count (which inflates LIBERO action blocks
    64x) by prefiltering on per-block (seq, frame) bounds and evaluating only actual unique codes.
    """
    nq = q_code.numel() // bq
    nkv = kv_code.numel() // bkv
    same = (q_code is kv_code) and (bq == bkv)
    q_np = q_code.detach().cpu().numpy().astype(np.int64).reshape(nq, bq)
    k_np = q_np if same else kv_code.detach().cpu().numpy().astype(np.int64).reshape(nkv, bkv)

    def _prep(arr):
        seqs, frms, nois = [], [], []
        has_v = np.zeros(arr.shape[0], dtype=bool)
        smin = np.zeros(arr.shape[0], dtype=np.int64)
        smax = np.zeros(arr.shape[0], dtype=np.int64)
        fmin = np.zeros(arr.shape[0], dtype=np.int64)
        fmax = np.zeros(arr.shape[0], dtype=np.int64)
        for idx in range(arr.shape[0]):
            u = np.unique(arr[idx])
            s = (u >> _SEQ_SHIFT) - 1
            f = ((u >> 1) & ((1 << _FRAME_BITS) - 1)) - 1
            n = u & 1
            seqs.append(s)
            frms.append(f)
            nois.append(n)
            v = s >= 0
            if v.any():
                has_v[idx] = True
                smin[idx], smax[idx] = int(s[v].min()), int(s[v].max())
                fmin[idx], fmax[idx] = int(f[v].min()), int(f[v].max())
        return seqs, frms, nois, has_v, smin, smax, fmin, fmax

    qs, qf, qn, qv, qsmin, qsmax, qfmin, qfmax = _prep(q_np)
    if same:
        ks, kf, kn, kv, ksmin, ksmax, kfmin, kfmax = qs, qf, qn, qv, qsmin, qsmax, qfmin, qfmax
    else:
        ks, kf, kn, kv, ksmin, ksmax, kfmin, kfmax = _prep(k_np)

    max_win = max(int(w) for w in windows)
    out_list = [np.zeros((nq, nkv), dtype=np.int8) for _ in windows]
    win_ints = [int(w) for w in windows]

    for i in range(nq):
        if not qv[i]:
            continue
        cand = kv & (qsmax[i] >= ksmin) & (qsmin[i] <= ksmax)
        if not cross:
            cand &= (qfmin[i] - kfmax <= max_win) & (kfmin - qfmax[i] <= max_win)
        j_list = np.flatnonzero(cand)
        if j_list.size == 0:
            continue
        sq = qs[i][:, None]
        fq = qf[i][:, None]
        nq_ = qn[i][:, None]
        u_q = sq.shape[0]
        sk_cat = np.concatenate([ks[j] for j in j_list])[None, :]
        lens = np.array([ks[j].shape[0] for j in j_list], dtype=np.int64)
        offs = np.empty(j_list.size, dtype=np.int64)
        offs[0] = 0
        if j_list.size > 1:
            np.cumsum(lens[:-1], out=offs[1:])
        if cross:
            m = (sq == sk_cat) & (sq >= 0) & (sk_cat >= 0)
            col_any = m.any(axis=0)
            col_all = m.all(axis=0)
            b_any = np.logical_or.reduceat(col_any, offs)
            b_all = np.logical_and.reduceat(col_all, offs)
            kd = np.where(b_all, 2, np.where(b_any, 1, 0)).astype(np.int8)
            for out in out_list:
                out[i, j_list] = kd
        else:
            fk_cat = np.concatenate([kf[j] for j in j_list])[None, :]
            nk_cat = np.concatenate([kn[j] for j in j_list])[None, :]
            c2c = (nq_ == 1) & (nk_cat == 1) & (fk_cat <= fq)
            n2c = (nq_ == 0) & (nk_cat == 1) & (fk_cat < fq)
            n2n = (nq_ == 0) & (nk_cat == 0) & (fk_cat == fq)
            base_m = (c2c | n2c | n2n) & (sq == sk_cat) & (sq >= 0) & (sk_cat >= 0)
            df = np.abs(fq - fk_cat)
            for w_idx, win in enumerate(win_ints):
                m = base_m & (df <= win)
                col_any = m.any(axis=0)
                col_all = m.all(axis=0)
                b_any = np.logical_or.reduceat(col_any, offs)
                b_all = np.logical_and.reduceat(col_all, offs)
                out_list[w_idx][i, j_list] = np.where(b_all, 2, np.where(b_any, 1, 0)).astype(np.int8)
    return [torch.from_numpy(o) for o in out_list]


def _classify(q_code, kv_code, bq, bkv, window_size, cross):
    """int8[nq, nkv]: 0 empty, 1 partial, 2 full, from the exact element predicate on unique codes."""
    return _classify_multi_win(q_code, kv_code, bq, bkv, (int(window_size),), cross)[0]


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
    wins = (4, 8, 12, 16, 20, 24, 32, 48, 64)
    for ch in (1, 2, 3, 4):
        seq, frame, noise, _ = build_mask_ids(latent_shape, action_shape, padded_length, ch, patch_size)
        code = encode_codes(seq, frame, noise)
        pad_blks = _pad_diagonal_blocks(code, bq, bkv) if padded_length > 0 else ()
        kinds = _classify_multi_win(code, code, bq, bkv, wins, False)
        for win, kind in zip(wins, kinds):
            for qb, kvb in pad_blks:
                if int(kind[qb, kvb]) == 0:
                    kind[qb, kvb] = 1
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


_TOKAMAX_CAPS_CACHE = {}


def _pad_diagonal_blocks(code, bq, bkv):
    """Set of (q_blk, kv_blk) pairs covering padding token diagonals."""
    pad_idx = torch.nonzero(code == 0, as_tuple=False).flatten()
    if pad_idx.numel() == 0:
        return ()
    return sorted(set(zip((pad_idx // bq).tolist(), (pad_idx // bkv).tolist())))


def tokamax_caps_for_shape(latent_shape, action_shape, padded_length, patch_size,
                           bq=SPLASH_BLOCK_Q, bkv=SPLASH_BLOCK_KV):
    """Cached upper-bound (a_cap, p_cap) for Tokamax 1D dynamic grid across chunk 1..4, window 0..64."""
    key = (tuple(latent_shape), tuple(action_shape), int(padded_length), tuple(patch_size), int(bq), int(bkv))
    if key in _TOKAMAX_CAPS_CACHE:
        return _TOKAMAX_CAPS_CACHE[key]
    max_a, max_p = 1, 1
    wins = (4, 8, 12, 16, 20, 24, 32, 48, 64)
    for ch in (1, 2, 3, 4):
        seq, frame, noise, _ = build_mask_ids(latent_shape, action_shape, padded_length, ch, patch_size)
        code = encode_codes(seq, frame, noise)
        pad_blks = _pad_diagonal_blocks(code, bq, bkv) if padded_length > 0 else ()
        kinds = _classify_multi_win(code, code, bq, bkv, wins, False)
        for kind in kinds:
            for qb, kvb in pad_blks:
                if int(kind[qb, kvb]) == 0:
                    kind[qb, kvb] = 1
            active = kind > 0
            n_act_f = int(active.sum().item()) + int((~active.any(dim=1)).sum().item())
            n_act_d = int(active.sum().item()) + int((~active.any(dim=0)).sum().item())
            max_a = max(max_a, n_act_f, n_act_d)
            max_p = max(max_p, int((kind == 1).sum().item()))
    a_cap = max(32, ((max_a + 127) // 128) * 128)
    p_cap = max(32, ((max_p + 127) // 128) * 128)
    _TOKAMAX_CAPS_CACHE[key] = (a_cap, p_cap)
    return _TOKAMAX_CAPS_CACHE[key]


def _tokamax_1d_schedule(kind_np, pid_grid, is_dkv, a_cap):
    """Build Tokamax 1D dynamic-grid arrays (active_rows, active_cols, block_mask, mask_next, num_active)."""
    bm_2d = kind_np.T if is_dkv else kind_np
    pg = pid_grid.T if is_dkv else pid_grid
    active_mask = bm_2d > 0
    empty_rows = ~active_mask.any(axis=1)
    if empty_rows.any():
        active_mask = active_mask.copy()
        active_mask[empty_rows, 0] = True
    coords = np.argwhere(active_mask)
    n_act = int(coords.shape[0])
    # Pad active_rows with -1 so find_bounds() sees active_rows[n_act - 1] != active_rows[n_act] (bounds_end=1).
    active_rows = np.full(a_cap, -1, dtype=np.int32)
    active_cols = np.zeros(a_cap, dtype=np.int32)
    block_mask = np.zeros(a_cap, dtype=np.int32)
    mask_next = np.zeros(a_cap, dtype=np.int32)
    if n_act > 0:
        r_idx = coords[:, 0].astype(np.int32)
        c_idx = coords[:, 1].astype(np.int32)
        active_rows[:n_act] = r_idx
        active_cols[:n_act] = c_idx
        bms = bm_2d[r_idx, c_idx].astype(np.int32)
        block_mask[:n_act] = bms
        pids = pg[r_idx, c_idx]
        is_part = pids >= 0
        if is_part.any():
            first_pid = int(pids[int(np.argmax(is_part))])
            idx_arr = np.where(is_part, np.arange(n_act, dtype=np.int32), n_act)
            next_idx = np.minimum.accumulate(idx_arr[::-1])[::-1]
            mask_next[:n_act] = np.where(next_idx < n_act, pids[np.minimum(next_idx, n_act - 1)], first_pid)
    return (
        torch.from_numpy(active_rows),
        torch.from_numpy(active_cols),
        torch.from_numpy(block_mask),
        torch.from_numpy(mask_next),
        torch.tensor([n_act], dtype=torch.int32),
    )


def build_tokamax_mask_arrays(q_code, window_size, bq=SPLASH_BLOCK_Q, bkv=SPLASH_BLOCK_KV,
                              a_cap=None, p_cap=None):
    """Build 1D dynamic active-block MaskInfo metadata arrays on CPU for Tokamax Splash Attention.

    Returns dict with int32 tensors:
      fwd_active_rows, fwd_active_cols, fwd_block_mask, fwd_mask_next: [a_cap]
      fwd_num_active: [1]
      dkv_active_rows, dkv_active_cols, dkv_block_mask, dkv_mask_next: [a_cap]
      dkv_num_active: [1]
      p_qi, p_kvi: [p_cap]
      static_key: (L, bq, bkv, a_cap, p_cap)
    """
    L = q_code.numel()
    if L % bq or L % bkv:
        raise ValueError(f"length {L} must be a multiple of {bq}, {bkv}")
    kind = _classify(q_code, q_code, bq, bkv, window_size, False)
    nq, nkv = kind.shape
    if (q_code == 0).any():
        for qb, kvb in _pad_diagonal_blocks(q_code, bq, bkv):
            if int(kind[qb, kvb]) == 0:
                kind[qb, kvb] = 1

    kind_np = kind.numpy()
    p_coords = np.argwhere(kind_np == 1)
    n_part = int(p_coords.shape[0])
    pid_grid = np.full((nq, nkv), -1, dtype=np.int32)
    if n_part > 0:
        pid_grid[p_coords[:, 0], p_coords[:, 1]] = np.arange(n_part, dtype=np.int32)

    active = kind_np > 0
    n_act_f = int(active.sum()) + int((~active.any(axis=1)).sum())
    n_act_d = int(active.sum()) + int((~active.any(axis=0)).sum())
    n_act_need = max(n_act_f, n_act_d, 1)
    if a_cap is None or n_act_need > a_cap:
        a_cap = max(32, ((n_act_need + 127) // 128) * 128)
    if p_cap is None or n_part > p_cap:
        p_cap = max(32, ((max(n_part, 1) + 127) // 128) * 128)

    p_qi = torch.zeros(p_cap, dtype=torch.int32)
    p_kvi = torch.zeros(p_cap, dtype=torch.int32)
    if n_part > 0:
        p_qi[:n_part] = torch.from_numpy(p_coords[:, 0].astype(np.int32))
        p_kvi[:n_part] = torch.from_numpy(p_coords[:, 1].astype(np.int32))

    fwd_r, fwd_c, fwd_bm, fwd_mn, fwd_na = _tokamax_1d_schedule(kind_np, pid_grid, False, a_cap)
    dkv_r, dkv_c, dkv_bm, dkv_mn, dkv_na = _tokamax_1d_schedule(kind_np, pid_grid, True, a_cap)

    return {
        "fwd_active_rows": fwd_r, "fwd_active_cols": fwd_c, "fwd_block_mask": fwd_bm,
        "fwd_mask_next": fwd_mn, "fwd_num_active": fwd_na,
        "dkv_active_rows": dkv_r, "dkv_active_cols": dkv_c, "dkv_block_mask": dkv_bm,
        "dkv_mask_next": dkv_mn, "dkv_num_active": dkv_na,
        "p_qi": p_qi, "p_kvi": p_kvi, "bq": bq, "bkv": bkv,
        "static_key": (L, bq, bkv, a_cap, p_cap),
    }


def reconstruct_tokamax_masks(tokamax_arrs, q_code, window_size):
    """Reconstruct dense bool[L, L] masks from BOTH Tokamax fwd and dkv 1D schedules (CPU verification helper)."""
    L = int(q_code.numel())
    bq, bkv = int(tokamax_arrs["bq"]), int(tokamax_arrs["bkv"])
    nq, nkv = L // bq, L // bkv
    p_qi = tokamax_arrs["p_qi"].numpy()
    p_kvi = tokamax_arrs["p_kvi"].numpy()
    qc = q_code.long()

    def _run_dir(prefix, is_dkv):
        rows = tokamax_arrs[f"{prefix}_active_rows"].numpy()
        cols = tokamax_arrs[f"{prefix}_active_cols"].numpy()
        bm = tokamax_arrs[f"{prefix}_block_mask"].numpy()
        mn = tokamax_arrs[f"{prefix}_mask_next"].numpy()
        n_act = int(tokamax_arrs[f"{prefix}_num_active"].item())
        a_cap = int(rows.shape[0])
        assert 0 < n_act <= a_cap
        # Mirror tokamax find_bounds(active_rows)
        b_start = (rows != np.roll(rows, 1)).astype(np.int32)
        b_end = (rows != np.roll(rows, -1)).astype(np.int32)
        b_start[0] = 1
        b_end[-1] = 1
        assert b_start[0] == 1 and b_end[n_act - 1] == 1, "active slice must start and terminate cleanly"

        out = torch.zeros((L, L), dtype=torch.bool)
        seen_rows = set()
        seen_pairs = set()
        cur_row = None
        for k in range(n_act):
            r, c, kd = int(rows[k]), int(cols[k]), int(bm[k])
            if b_start[k]:
                assert cur_row is None and r not in seen_rows, f"row {r} re-initialized at k={k}"
                cur_row = r
                seen_rows.add(r)
            assert r == cur_row, f"row changed without bounds_start at k={k}"
            assert (r, c) not in seen_pairs, f"duplicate block ({r},{c}) at k={k}"
            seen_pairs.add((r, c))
            qb, kvb = (c, r) if is_dkv else (r, c)
            rs, cs = slice(qb * bq, (qb + 1) * bq), slice(kvb * bkv, (kvb + 1) * bkv)
            if kd == 2:
                out[rs, cs] = True
            elif kd == 1:
                pid = int(mn[k])
                assert int(p_qi[pid]) == qb and int(p_kvi[pid]) == kvb, (
                    f"{prefix} mask_next[{k}]={pid} -> ({p_qi[pid]},{p_kvi[pid]}) != ({qb},{kvb})"
                )
                out[rs, cs] = kernel_predicate(qc[rs, None], qc[None, cs], int(window_size), False)
            if b_end[k]:
                cur_row = None
        expected_rows = nkv if is_dkv else nq
        assert len(seen_rows) == expected_rows, f"{prefix} visited {len(seen_rows)} != {expected_rows} rows"
        return out

    return _run_dir("fwd", False), _run_dir("dkv", True)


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
