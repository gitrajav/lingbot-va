# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
"""Float32 cos/sin RoPE for TPU (no float64/complex hardware support)."""
import torch


def forward_real_rope(rope, grid_ids, target_device=None):
    """Compute cat([cos, sin], -1) in float32, shape [B, L, head_dim].

    Angles and cos/sin are computed on the host from the same float64 product rounded to
    float32 as upstream torch.polar. Zero padding yields cos = sin = 0, matching complex pad.
    Pass CPU `grid_ids` with `target_device` to avoid an unnecessary device-to-host sync.
    """
    dst = target_device if target_device is not None else grid_ids.device
    with torch.no_grad():
        g = grid_ids.detach() if grid_ids.device.type == "cpu" else grid_ids.detach().to("cpu")
        freqs = torch.cat([
            g[:, 0, :].unsqueeze(-1) * rope.f_freqs_base,
            g[:, 1, :].unsqueeze(-1) * rope.h_freqs_base,
            g[:, 2, :].unsqueeze(-1) * rope.w_freqs_base,
        ], dim=-1).float()
        return torch.cat([torch.cos(freqs), torch.sin(freqs)], dim=-1).to(dst)


def apply_rotary_emb_real(x, cos_sin):
    """Same math as the complex path: pairs (x[2i], x[2i+1]) rotated by angle i, in float32.

    x: [B, L, H, D]; cos_sin: [B, L, 1, D] = cat(cos, sin) over D/2 angles.
    """
    half = cos_sin.shape[-1] // 2
    cos, sin = cos_sin[..., :half], cos_sin[..., half:]
    xf = x.float().unflatten(-1, (-1, 2))
    a, b = xf[..., 0], xf[..., 1]
    out = torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2)
    return out.to(x.dtype)
