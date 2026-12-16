"""TPU: torch_tpu bridge of the DF attention kernel vs float32 dense masked baseline (torch on CPU).

python tests/tpu_attention_torch_check.py
Also counts distinct kernel compiles across many (chunk, window) pairs at one length.
"""
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "wan_va"))
import torch  # noqa: E402
import torch_tpu  # noqa: E402,F401

from modules import tpu_attention as ta  # noqa: E402
from modules import tpu_attention_torch as tat  # noqa: E402


def baseline(q, k, v, m, valid):
    q, k, v = (x.double() for x in (q, k, v))
    s = torch.einsum("hqd,hkd->hqk", q, k) / q.shape[-1] ** 0.5
    s = s.masked_fill(~m, float("-inf"))
    s = torch.where(valid[:, None], s, torch.zeros_like(s))
    p = torch.softmax(s, -1) * valid[:, None]
    return torch.einsum("hqk,hkd->hqd", p, v)


def rel(a, b):
    return float((a.double() - b).norm() / (b.norm() + 1e-30))


def one(lat, act, chunk, window, H, dtype, dev, seed):
    total = lat[0] * (lat[2] * (lat[3] // 2) * (lat[4] // 2) * 2 + act[2] * act[3] * act[4] * 2)
    pad = (ta.ALIGN - total % ta.ALIGN) % ta.ALIGN
    s, f, n, _ = ta.build_mask_ids(lat, act, pad, chunk, (1, 2, 2))
    code = ta.encode_codes(s, f, n)
    info = ta.build_block_mask_info(code, code, window)
    dm = tat.DeviceMask(info, dev)
    L = code.numel()
    g = torch.Generator().manual_seed(seed)
    q, k, v, do = (torch.randn(H, L, 128, generator=g).to(dtype) for _ in range(4))
    qd, kd, vd = (x.to(dev).requires_grad_(True) for x in (q, k, v))
    t = time.time()
    o = tat.df_attention(qd, kd, vd, dm)
    o.backward(do.to(dev))
    torch.accelerator.synchronize()
    secs = time.time() - t
    m = ta.dense_self_mask(s, f, n, window)
    valid = s >= 0
    qr, kr, vr = (x.double().requires_grad_(True) for x in (q, k, v))
    ro = baseline(qr, kr, vr, m, valid)
    ro.backward(do.double())
    r = {"L": L, "chunk": chunk, "window": window, "dtype": str(dtype), "secs_first": round(secs, 2),
         "o": rel(o.detach().cpu(), ro.detach()), "dq": rel(qd.grad.cpu(), qr.grad), "dk": rel(kd.grad.cpu(), kr.grad),
         "dv": rel(vd.grad.cpu(), vr.grad), "static_key": list(info.static_key),
         "visited_frac": float((info.kind > 0).float().mean())}
    return r


def main():
    dev = torch.device("tpu", 0)
    H = int(os.environ.get("NHEADS", "4"))
    worst = {}
    cases = [((1, 48, 4, 8, 8), (1, 30, 4, 16, 1), 2, 2), ((2, 48, 3, 8, 4), (2, 30, 3, 8, 2), 1, 1),
             ((3, 48, 2, 4, 4), (3, 30, 2, 16, 1), 1, 0), ((1, 48, 10, 32, 40), (1, 30, 10, 16, 1), 2, 4),
             ((2, 48, 6, 32, 40), (2, 30, 6, 16, 1), 3, 64)]
    for dtype in (torch.float32, torch.bfloat16):
        for i, (lat, act, chunk, window) in enumerate(cases):
            r = one(lat, act, chunk, window, H, dtype, dev, i)
            key = str(dtype)
            worst.setdefault(key, {})
            for kk in ("o", "dq", "dk", "dv"):
                worst[key][kk] = max(worst[key].get(kk, 0.0), r[kk])
            print("TORCH_KERNEL_CASE " + json.dumps(r), flush=True)
    print("TORCH_KERNEL_WORST " + json.dumps(worst), flush=True)
    # Compile bucketing: one geometry, many (chunk, window) pairs.
    rng = random.Random(0)
    keys = set()
    lat, act = (1, 48, 12, 32, 40), (1, 30, 12, 16, 1)
    for _ in range(int(os.environ.get("NPAIRS", "40"))):
        chunk, window = rng.randint(1, 4), rng.randint(4, 64)
        r = one(lat, act, chunk, window, 2, torch.bfloat16, dev, 0)
        keys.add(tuple(r["static_key"]))
    print("COMPILE_BUCKETS " + json.dumps({"pairs": int(os.environ.get("NPAIRS", "40")),
                                           "distinct_static_keys": len(keys), "keys": sorted(keys)}), flush=True)


if __name__ == "__main__":
    main()
