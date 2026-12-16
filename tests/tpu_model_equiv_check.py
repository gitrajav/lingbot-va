"""Tiny WanTransformer3DModel: attn_mode="tpu_df" on TPU vs attn_mode="flex" on CPU (bf16 params, as FSDP param_dtype upstream).

Checks forward output and parameter gradients agree, with multi clip batches and padding. Uses the real
model code paths (input embed, RoPE, block causal self attention, cross attention, padding).
python tests/tpu_model_equiv_check.py
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "wan_va"))


from modules import model as model_mod  # noqa: E402
from utils.utils import get_mesh_id  # noqa: E402

TINY = dict(patch_size=[1, 2, 2], num_attention_heads=2, attention_head_dim=128, in_channels=48,
            out_channels=48, action_dim=30, text_dim=64, freq_dim=32, ffn_dim=256, num_layers=2,
            cross_attn_norm=True, eps=1e-6, rope_max_seq_len=1024)


def make_inputs(B, F, H, W, A, chunk, window, g):
    def grid(f, h, w, t, action):
        return get_mesh_id(f, h, w, t, action=action)[None].repeat(B, 1, 1)

    def side(c, f, h, w, action):
        return dict(noisy_latents=torch.randn(B, c, f, h, w, generator=g),
                    latent=torch.randn(B, c, f, h, w, generator=g),
                    timesteps=torch.rand(B, f, generator=g) * 1000,
                    cond_timesteps=torch.zeros(B, f),
                    grid_id=grid(f if action else f, (h if action else h // 2), (w if action else w // 2),
                                 1 if action else 0, action))
    lat = side(48, F, H, W, False)
    act = side(30, F, A, 1, True)
    lat["text_emb"] = torch.randn(B, 512, 64, generator=g).to(torch.bfloat16)
    return {"latent_dict": lat, "action_dict": act, "chunk_size": chunk, "window_size": window}


def to(d, dev):
    if isinstance(d, dict):
        return {k: to(v, dev) for k, v in d.items()}
    return d.to(dev) if torch.is_tensor(d) else d


def run(model, inp):
    model.zero_grad(set_to_none=True)
    lat, act = model(inp, train_mode=True)
    loss = lat.float().pow(2).mean() + act.float().pow(2).mean()
    loss.backward()
    return lat.detach().float().cpu(), act.detach().float().cpu(), {
        n: p.grad.detach().float().cpu() for n, p in model.named_parameters() if p.grad is not None}


def rel(a, b):
    return float((a.double() - b.double()).norm() / (b.double().norm() + 1e-30))


def dense_flex(q, k, v, block_mask=None, kernel_options=None):
    """Exact FlexAttention semantics on CPU with autograd: dense mask from the upstream mask_mod.

    Rows with no allowed key give output 0, as flex_attention does.
    """
    Lq, Lk = q.shape[-2], k.shape[-2]
    m = block_mask.mask_mod(torch.tensor(0), torch.tensor(0), torch.arange(Lq)[:, None], torch.arange(Lk)[None, :])
    s = torch.einsum("bhqd,bhkd->bhqk", q.float(), k.float()) / q.shape[-1] ** 0.5
    s = s.masked_fill(~m, float("-inf"))
    any_ = m.any(-1, keepdim=True)
    p = torch.softmax(torch.where(any_, s, torch.zeros_like(s)), -1) * any_
    return torch.einsum("bhqk,bhkd->bhqd", p, v.float()).to(q.dtype)


class _DenseBlockMask:
    def __init__(self, mask_mod):
        self.mask_mod = mask_mod


def _dense_create_block_mask(mask_mod, B, H, Lq, Lk, device=None, _compile=False):
    return _DenseBlockMask(mask_mod)


def global_rel(a, b):
    num = sum(float((a[n].double() - b[n].double()).pow(2).sum()) for n in b)
    den = sum(float(b[n].double().pow(2).sum()) for n in b)
    return (num / den) ** 0.5


def main():
    import torch_tpu  # noqa: F401
    dev = torch.device("tpu", 0)
    model_mod.FlexAttnFunc.flex_attn = dense_flex
    model_mod.FlexAttnFunc.compiled_create_block_mask = _dense_create_block_mask
    torch.manual_seed(0)
    ref = model_mod.WanTransformer3DModel(attn_mode="flex", **TINY).to(torch.bfloat16)
    tpu = model_mod.WanTransformer3DModel(attn_mode="tpu_df", **TINY).to(torch.bfloat16)
    tpu.load_state_dict(ref.state_dict())
    tpu = tpu.to(dev)
    # Same model on TPU with dense masked attention (upstream mask_mod): isolates the kernel.
    dense_tpu = model_mod.WanTransformer3DModel(attn_mode="flex", **TINY).to(torch.bfloat16)
    dense_tpu.load_state_dict(ref.state_dict())
    dense_tpu = dense_tpu.to(dev)
    worst = {}
    for i, (B, F, H, W, A, chunk, window) in enumerate([(1, 4, 8, 8, 16, 2, 2), (2, 3, 8, 4, 8, 1, 1),
                                                        (3, 2, 4, 4, 16, 1, 0), (1, 6, 16, 20, 16, 3, 64)]):
        g = torch.Generator().manual_seed(i)
        inp = make_inputs(B, F, H, W, A, chunk, window, g)
        rl, ra, rg = run(ref, inp)
        tl, ta_, tg = run(tpu, to(inp, dev))
        dl, da, dg = run(dense_tpu, to(inp, dev))
        r = {"case": i, "B": B, "F": F, "HW": [H, W], "chunk": chunk, "window": window,
             "kernel_vs_dense_tpu": {"latent": rel(tl, dl), "action": rel(ta_, da), "grad_global": global_rel(tg, dg)},
             "dense_tpu_vs_cpu": {"latent": rel(dl, rl), "action": rel(da, ra), "grad_global": global_rel(dg, rg)},
             "kernel_vs_cpu": {"latent": rel(tl, rl), "action": rel(ta_, ra), "grad_global": global_rel(tg, rg)},
             "n_grads": len(rg)}
        for grp in ("kernel_vs_dense_tpu", "dense_tpu_vs_cpu", "kernel_vs_cpu"):
            for k, v in r[grp].items():
                worst[f"{grp}.{k}"] = max(worst.get(f"{grp}.{k}", 0.0), v)
        print("MODEL_EQUIV " + json.dumps(r), flush=True)
    print("MODEL_EQUIV_WORST " + json.dumps(worst), flush=True)


if __name__ == "__main__":
    main()
