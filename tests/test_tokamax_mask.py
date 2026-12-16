"""CPU bit-exactness and static-cap invariance tests for Tokamax 1D dynamic MaskInfo vs upstream FlexAttnFunc."""
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "wan_va"))
from modules.model import FlexAttnFunc  # noqa: E402
from modules import tpu_attention as ta  # noqa: E402


def upstream_self(seq, frame, noise, w):
    mm = FlexAttnFunc._get_mask_mod(seq, frame, noise, w)
    L = seq.numel()
    q = torch.arange(L)[:, None]
    k = torch.arange(L)[None, :]
    return mm(torch.tensor(0), torch.tensor(0), q, k)


def verify_small_case(B, LF, LH, LW, AF, AH, AW, chunk, window, bq, bkv):
    lat = (B, 48, LF, LH, LW)
    act = (B, 30, AF, AH, AW)
    patch = (1, 2, 2)
    unit = max(ta.ALIGN, bq, bkv, 128)
    total = B * (LF * (LH // 2) * (LW // 2) * 2 + AF * AH * AW * 2)
    pad = (unit - total % unit) % unit
    s, f, n, _ = ta.build_mask_ids(lat, act, pad, chunk, patch)
    code = ta.encode_codes(s, f, n)
    ref = upstream_self(s, f, n, window)

    a_cap, p_cap = ta.tokamax_caps_for_shape(lat, act, pad, patch, bq=bq, bkv=bkv)
    arrs = ta.build_tokamax_mask_arrays(code, window, bq=bq, bkv=bkv, a_cap=a_cap, p_cap=p_cap)
    # Static key must match precomputed caps for window <= 64 and chunk in 1..4.
    assert arrs["static_key"] == (code.numel(), bq, bkv, a_cap, p_cap), (
        f"cap overflow: got {arrs['static_key']} vs expected {(code.numel(), bq, bkv, a_cap, p_cap)}"
    )

    # Verify JAX Splash mask builder also supports asymmetric bq != bkv with padding.
    w_fwd, w_dkv, sp_pcap = ta.splash_caps_for_shape(lat, act, pad, patch, bq=bq, bkv=bkv)
    sp_arrs = ta.build_splash_mask_arrays(code, window, bq=bq, bkv=bkv, w_fwd=w_fwd, w_dkv=w_dkv, p_cap=sp_pcap)
    assert sp_arrs["static_key"] == (code.numel(), bq, bkv, w_fwd, w_dkv, sp_pcap), (
        f"splash cap overflow: got {sp_arrs['static_key']} vs expected {(code.numel(), bq, bkv, w_fwd, w_dkv, sp_pcap)}"
    )

    fwd_m, dkv_m = ta.reconstruct_tokamax_masks(arrs, code, window)
    assert torch.equal(fwd_m, ref), f"Tokamax fwd mask mismatch (B={B},L={code.numel()},ch={chunk},win={window})"
    assert torch.equal(dkv_m, ref), f"Tokamax dkv mask mismatch (B={B},L={code.numel()},ch={chunk},win={window})"

    # Padding tokens must never attend or be attended to in the reconstructed predicate mask.
    if pad > 0:
        assert not fwd_m[-pad:, :].any() and not fwd_m[:, -pad:].any()
        assert not dkv_m[-pad:, :].any() and not dkv_m[:, -pad:].any()

    # Verify active_rows tail is padded with -1 and active block_mask tail is 0.
    for prefix in ("fwd", "dkv"):
        n_act = int(arrs[f"{prefix}_num_active"].item())
        rows = arrs[f"{prefix}_active_rows"]
        bm = arrs[f"{prefix}_block_mask"]
        mn = arrs[f"{prefix}_mask_next"]
        assert (rows[:n_act] >= 0).all()
        if n_act < a_cap:
            assert (rows[n_act:] == -1).all()
            assert (bm[n_act:] == 0).all()
        assert (mn >= 0).all() and (mn < p_cap).all()


def verify_large_buckets():
    specs = [
        ("rt_nF030", (1, 48, 30, 24, 20), (1, 30, 30, 16, 1), 8192),
        ("rt_F057", (1, 48, 57, 24, 20), (1, 30, 57, 16, 1), 15872),
        ("rt_F062", (1, 48, 62, 24, 20), (1, 30, 62, 16, 1), 16896),
        ("rt_F201", (1, 48, 201, 24, 20), (1, 30, 201, 16, 1), 54784),
        ("rt_F224", (1, 48, 224, 24, 20), (1, 30, 224, 16, 1), 60928),
        ("lb_mc13xF94", (13, 48, 94, 8, 16), (13, 30, 94, 4, 1), 88064),
        ("lb_mc7xF199", (7, 48, 199, 8, 16), (7, 30, 199, 4, 1), 100352),
        ("rt_mc8xF48", (8, 48, 48, 24, 20), (8, 30, 48, 16, 1), 104448),
        ("rt_F587", (1, 48, 587, 24, 20), (1, 30, 587, 16, 1), 159744),
    ]
    patch = (1, 2, 2)
    for label, lat, act, target_L in specs:
        raw = lat[0] * (lat[2] * (lat[3] // 2) * (lat[4] // 2) * 2 + act[2] * act[3] * act[4] * 2)
        pad = target_L - raw
        assert pad >= 0
        a_cap, p_cap = ta.tokamax_caps_for_shape(lat, act, pad, patch)
        keys = set()
        max_n_act = 0
        # Exhaustively verify every window in 0..64 for tricky mid-length/multi-clip buckets,
        # and dense sweep including non-power-of-two windows for all buckets.
        full_sweep = label in ("rt_F057", "rt_F062", "lb_mc7xF199")
        wins = tuple(range(0, 65)) if full_sweep else (0, 1, 4, 12, 19, 20, 23, 32, 47, 48, 63, 64)
        for ch in (1, 2, 3, 4):
            s, f, n, _ = ta.build_mask_ids(lat, act, pad, ch, patch)
            code = ta.encode_codes(s, f, n)
            for win in wins:
                arrs = ta.build_tokamax_mask_arrays(code, win, a_cap=a_cap, p_cap=p_cap)
                keys.add(arrs["static_key"])
                n_f = int(arrs["fwd_num_active"].item())
                n_d = int(arrs["dkv_num_active"].item())
                assert n_f == n_d and 0 < n_f <= a_cap
                max_n_act = max(max_n_act, n_f)
                # Spot check block-sampled bit-exactness on win=64, ch=2.
                if ch == 2 and win == 64:
                    unit = 512
                    nb = target_L // unit
                    picks = sorted(set([0, nb // 3, (2 * nb) // 3, nb - 1]))
                    idx = np.concatenate([np.arange(b * unit, (b + 1) * unit, dtype=np.int64) for b in picks])
                    idx_t = torch.from_numpy(idx)
                    sub_s, sub_f, sub_n = s[idx_t], f[idx_t], n[idx_t]
                    sub_code = ta.encode_codes(sub_s, sub_f, sub_n)
                    sub_arrs = ta.build_tokamax_mask_arrays(sub_code, win)
                    fwd_m, dkv_m = ta.reconstruct_tokamax_masks(sub_arrs, sub_code, win)
                    ref = upstream_self(sub_s, sub_f, sub_n, win)
                    assert torch.equal(fwd_m, ref) and torch.equal(dkv_m, ref)
        assert len(keys) == 1, f"{label}: expected 1 static key across {4 * len(wins)} (ch,win) pairs, got {keys}"
        if full_sweep:
            w_fwd, w_dkv, sp_pcap = ta.splash_caps_for_shape(lat, act, pad, patch)
            s_keys = set()
            for ch in (1, 2, 3, 4):
                s, f, n, _ = ta.build_mask_ids(lat, act, pad, ch, patch)
                code = ta.encode_codes(s, f, n)
                for win in (0, 19, 20, 23, 47, 64):
                    s_arrs = ta.build_splash_mask_arrays(code, win, w_fwd=w_fwd, w_dkv=w_dkv, p_cap=sp_pcap)
                    s_keys.add(s_arrs["static_key"])
            assert len(s_keys) == 1, f"{label}: JAX Splash cap overflow: {s_keys}"
        smem_kb = (6 * a_cap * 4) / 1024.0
        print(f"BUCKET {label:12s} L={target_L:6d} a_cap={a_cap:5d} max_n_act={max_n_act:5d} "
              f"p_cap={p_cap:4d} smem_6x_i32={smem_kb:6.1f}KB keys=1 ({4 * len(wins)} pairs) OK")


def main():
    fixed = [
        (1, 4, 4, 4, 4, 2, 1, 1, 0, 512, 512),
        (1, 6, 4, 4, 6, 2, 1, 2, 1, 512, 512),
        (2, 4, 4, 4, 4, 4, 1, 2, 4, 512, 512),
        (3, 5, 2, 4, 5, 2, 1, 3, 64, 512, 512),
        (2, 8, 4, 2, 8, 1, 1, 4, 2, 512, 512),
        (2, 8, 6, 4, 8, 4, 1, 2, 3, 512, 512),
        (1, 9, 24, 20, 9, 16, 1, 1, 12, 512, 512),
        (1, 9, 24, 20, 9, 16, 1, 3, 56, 256, 512),
        (1, 9, 24, 20, 9, 16, 1, 4, 64, 512, 256),
        (1, 10, 8, 8, 10, 4, 1, 2, 8, 128, 128),
    ]
    for args in fixed:
        verify_small_case(*args)

    rng = random.Random(20261216)
    for _ in range(20):
        B = rng.choice([1, 2, 3])
        LF = rng.randint(2, 10)
        LH = rng.choice([2, 4, 6, 8])
        LW = rng.choice([2, 4, 6, 8])
        AH = rng.choice([1, 2, 4, 8])
        chunk = rng.choice([1, 2, 3, 4])
        win = rng.choice([0, 1, 2, 3, 4, 8, 16, 32, 64])
        bq, bkv = rng.choice([(512, 512), (256, 512), (512, 256), (128, 128)])
        verify_small_case(B, LF, LH, LW, LF, AH, 1, chunk, win, bq, bkv)

    print(f"SMALL_CASES OK ({len(fixed) + 20} bit-exact fwd+dkv cases)")
    verify_large_buckets()
    print("ALL TOKAMAX MASK TESTS PASSED")


if __name__ == "__main__":
    main()
