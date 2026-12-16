"""Numerics of the TPU block-sparse attention kernel vs a float32 dense masked baseline.

Run on CPU (interpret mode): JAX_PLATFORMS=cpu python tests/tpu_attention_kernel_check.py
Run on TPU: python tests/tpu_attention_kernel_check.py [--bf16]
Prints one JSON line per case with relative L2 errors of o, dq, dk, dv.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "wan_va"))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from modules import tpu_attention as ta  # noqa: E402
from modules import tpu_attention_kernel as tk  # noqa: E402


def sched_of(idx, kind):
    return jnp.asarray((idx.numpy().astype(np.int32) << 2) | kind.numpy().astype(np.int32))


def dense_baseline(q, k, v, m, valid, D):
    sc = jnp.einsum("hqd,hkd->hqk", q.astype(jnp.float32), k.astype(jnp.float32),
                    precision=jax.lax.Precision.HIGHEST) / np.sqrt(D)
    sc = jnp.where(m, sc, -jnp.inf)
    sc = jnp.where(valid[:, None], sc, 0.0)
    p = jax.nn.softmax(sc, -1)
    p = jnp.where(valid[:, None], p, 0.0)
    return jnp.einsum("hqk,hkd->hqd", p, v.astype(jnp.float32), precision=jax.lax.Precision.HIGHEST)


def run_case(seq, frame, noise, window, bq, bkv, H, D, dtype, interpret, seed):
    code = ta.encode_codes(seq, frame, noise)
    info = ta.build_block_mask_info(code, code, window, False, bq, bkv)
    L = code.numel()
    rng = np.random.default_rng(seed)
    mk = lambda: jnp.asarray(rng.standard_normal((H, L, D)), jnp.float32)  # noqa: E731
    q32, k32, v32, do32 = mk(), mk(), mk(), mk()
    q, k, v, do = (x.astype(dtype) for x in (q32, k32, v32, do32))
    qc = jnp.asarray(code.numpy())
    sch, scht = sched_of(info.fwd_idx, info.fwd_kind), sched_of(info.dkv_idx, info.dkv_kind)
    win = jnp.asarray(info.window.numpy())
    o, lse = tk.attention_fwd(q, k, v, qc, qc, sch, win, bq=bq, bkv=bkv, cross=False, interpret=interpret)
    dq, dk, dv = tk.attention_bwd(q, k, v, o, lse, do, qc, qc, sch, scht, win, bq=bq, bkv=bkv, cross=False,
                                  interpret=interpret)
    m = jnp.asarray(ta.dense_self_mask(seq, frame, noise, window).numpy())
    valid = jnp.asarray((seq >= 0).numpy())
    # Baseline uses the same (possibly bf16 rounded) inputs, upcast to f32.
    f = lambda a, b, c: dense_baseline(a, b, c, m, valid, D)  # noqa: E731
    ro, vjp = jax.vjp(f, q.astype(jnp.float32), k.astype(jnp.float32), v.astype(jnp.float32))
    rdq, rdk, rdv = vjp(do.astype(jnp.float32))

    def rel(a, b):
        b = np.asarray(b, np.float64)
        return float(np.linalg.norm(np.asarray(a, np.float64) - b) / (np.linalg.norm(b) + 1e-30))

    fl = lambda b: rel(jnp.asarray(b).astype(dtype), b)  # noqa: E731  storage rounding floor
    return {"L": L, "o": rel(o, ro), "dq": rel(dq, rdq), "dk": rel(dk, rdk), "dv": rel(dv, rdv),
            "floor_o": fl(ro), "floor_dq": fl(rdq), "floor_dk": fl(rdk), "floor_dv": fl(rdv),
            "pad_out_max": float(jnp.abs(jnp.where(valid[None, :, None], 0, o.astype(jnp.float32))).max()),
            "pad_dk_max": float(jnp.abs(jnp.where(valid[None, :, None], 0, dk.astype(jnp.float32))).max()),
            "visited_blocks": int((info.kind > 0).sum()), "total_blocks": int(info.kind.numel()),
            "width_fwd": int(info.fwd_idx.shape[1]), "width_dkv": int(info.dkv_idx.shape[1])}


def cases(small):
    # (latent_shape, action_shape, chunk, window, bq, bkv)
    c = [((1, 48, 4, 8, 8), (1, 30, 4, 16, 1), 2, 2, 128, 128),
         ((2, 48, 3, 8, 4), (2, 30, 3, 8, 2), 1, 1, 128, 256),
         ((3, 48, 2, 4, 4), (3, 30, 2, 16, 1), 1, 0, 128, 128),
         ((1, 48, 6, 8, 8), (1, 30, 6, 16, 1), 3, 4, 256, 128)]
    if not small:
        c += [((1, 48, 10, 32, 40), (1, 30, 10, 16, 1), 2, 4, 512, 512),
              ((2, 48, 8, 32, 40), (2, 30, 8, 16, 1), 1, 3, 512, 512),
              ((1, 48, 20, 32, 40), (1, 30, 20, 16, 1), 4, 64, 512, 512)]
    return c


def main():
    interpret = jax.devices()[0].platform != "tpu"
    dtype = jnp.bfloat16 if "--bf16" in sys.argv else jnp.float32
    H = int(os.environ.get("NHEADS", "2"))
    worst = {k: 0.0 for k in ("o", "dq", "dk", "dv", "floor_o", "floor_dq", "floor_dk", "floor_dv")}
    for n, (lat, act, chunk, window, bq, bkv) in enumerate(cases(interpret)):
        total = lat[0] * (lat[2] * (lat[3] // 2) * (lat[4] // 2) * 2 + act[2] * act[3] * act[4] * 2)
        pad = (ta.ALIGN - total % ta.ALIGN) % ta.ALIGN
        s, f, nz, _ = ta.build_mask_ids(lat, act, pad, chunk, (1, 2, 2))
        t = time.time()
        r = run_case(s, f, nz, window, bq, bkv, H, 128, dtype, interpret, seed=n)
        r.update({"case": n, "lat": lat, "chunk": chunk, "window": window, "bq": bq, "bkv": bkv,
                  "dtype": str(jnp.dtype(dtype)), "secs": round(time.time() - t, 2)})
        for key in worst:
            worst[key] = max(worst[key], r[key])
        print("KERNEL_CASE " + json.dumps(r), flush=True)
    print("KERNEL_WORST " + json.dumps(worst), flush=True)


if __name__ == "__main__":
    main()
