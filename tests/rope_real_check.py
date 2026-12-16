"""float32 cos/sin RoPE vs the upstream float64 complex RoPE (CPU; also runnable on TPU with --tpu).

Prints max abs diff of rotated q for realistic grid ids (latent frames up to 64, action fractional frames).
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "wan_va"))
from modules.model import WanRotaryPosEmbed  # noqa: E402
from modules.tpu_rope import apply_rotary_emb_real, forward_real_rope  # noqa: E402
from utils.utils import get_mesh_id  # noqa: E402


def complex_apply(x, freqs):
    xc = torch.view_as_complex(x.to(torch.float64).reshape(*x.shape[:3], -1, 2))
    return torch.view_as_real(xc * freqs).flatten(3)


def main():
    dev = torch.device("cpu")
    if "--tpu" in sys.argv:
        import torch_tpu  # noqa: F401
        dev = torch.device("tpu", 0)
    rope = WanRotaryPosEmbed(128, (1, 2, 2), 1024)
    lat = get_mesh_id(64, 16, 20, 0)
    act = get_mesh_id(64, 16, 1, 1, action=True)
    grid = torch.cat([lat, act], dim=1)[None]  # [1, 4, L]
    ref_freqs = rope(grid)[:, :, None]  # complex64 on CPU (upstream)
    g = torch.Generator().manual_seed(0)
    res = {}
    for dtype in (torch.float32, torch.bfloat16):
        x = torch.randn(1, grid.shape[-1], 24, 128, generator=g).to(dtype)
        ref = complex_apply(x, ref_freqs)
        cs = forward_real_rope(rope, grid.to(dev))[:, :, None]
        out = apply_rotary_emb_real(x.to(dev), cs).cpu()
        # Upstream casts the float64 result back to x.dtype.
        ref_cast = ref.to(dtype)
        res[str(dtype)] = {
            "max_abs_vs_f64": float((out.double() - ref).abs().max()),
            "max_abs_vs_upstream_cast": float((out.double() - ref_cast.double()).abs().max()),
            "frac_bitexact_vs_upstream_cast": float((out == ref_cast).float().mean()),
            "max_abs_upstream_cast_vs_f64": float((ref_cast.double() - ref).abs().max()),
        }
    res["device"] = str(dev)
    res["L"] = int(grid.shape[-1])
    res["max_angle"] = float(grid[:, :3].abs().max())
    print("ROPE_CHECK " + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
