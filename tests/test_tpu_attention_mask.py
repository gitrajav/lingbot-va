"""CPU equivalence of the TPU block-causal mask vs upstream FlexAttnFunc mask_mods."""
import random
import sys
import os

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


def upstream_cross(seq, text):
    mm = FlexAttnFunc._get_cross_mask_mod(seq, text)
    return mm(torch.tensor(0), torch.tensor(0), torch.arange(seq.numel())[:, None], torch.arange(text.numel())[None, :])


def case(B, LF, LH, LW, AF, AH, AW, chunk, window, align, bq, bkv):
    lat = (B, 48, LF, LH, LW)
    act = (B, 30, AF, AH, AW)
    total = B * (LF * (LH // 2) * (LW // 2) * 2 + AF * AH * AW * 2)
    pad = (align - total % align) % align
    s, f, n, t = ta.build_mask_ids(lat, act, pad, chunk, (1, 2, 2))
    ref = upstream_self(s, f, n, window)
    assert torch.equal(ta.dense_self_mask(s, f, n, window), ref)
    assert torch.equal(ta.kernel_dense_self_mask(s, f, n, window, bq, bkv), ref)
    cref = upstream_cross(s, t)
    assert torch.equal(ta.dense_cross_mask(s, t), cref)
    assert torch.equal(ta.kernel_dense_cross_mask(s, t, bq, 512), cref)
    info = ta.build_block_mask_info(ta.encode_codes(s, f, n), ta.encode_codes(s, f, n), window, False, bq, bkv)
    kinds = info.kind
    return total + pad, (kinds == 0).float().mean().item(), (kinds == 1).float().mean().item()


def main():
    rng = random.Random(0)
    n = 0
    for _ in range(int(os.environ.get("NCASES", "40"))):
        B = rng.choice([1, 1, 2, 3])
        LF = rng.choice([2, 3, 4, 6, 8])
        LH, LW = rng.choice([(4, 4), (6, 8), (8, 4), (16, 20)])
        AF = LF
        AH, AW = rng.choice([(16, 1), (4, 1), (8, 2)])
        chunk = rng.randint(1, 4)
        window = rng.randint(0, 8)
        bq, bkv = rng.choice([(128, 128), (256, 128), (128, 256), (512, 512)])
        L, empty, partial = case(B, LF, LH, LW, AF, AH, AW, chunk, window, 512, bq, bkv)
        n += 1
    print(f"OK {n} cases; last L={L} empty={empty:.3f} partial={partial:.3f}")


if __name__ == "__main__":
    main()
