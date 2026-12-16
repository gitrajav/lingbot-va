"""CPU plumbing smoke test for the proxy-common trainer (2-layer model, tiny shapes, gloo).

Run:  bash tests/run_cpu_smoke.sh   (wraps this file in systemd-run MemoryMax=8G + torchrun)

Phases (selected with --phase, driven by run_cpu_smoke.sh):
  make     write a tiny transformer checkpoint and a pack under --work
  train    run wan_va.train in-process with eager flex attention (compiled flex has no CPU
           lowering in torch 2.9), or with a dense masked SDPA stand-in where torch refuses
           flex_attention backward on CPU (torch 2.11), forwarding --set overrides
  check    assert stand-in == flex_attention, determinism, bit-exact resume, metrics schema
           and strict safetensors reload
"""
import argparse
import hashlib
import json
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "wan_va"))

TINY = dict(patch_size=[1, 2, 2], num_attention_heads=2, attention_head_dim=24, in_channels=48,
            out_channels=48, action_dim=30, text_dim=64, freq_dim=32, ffn_dim=64, num_layers=2,
            cross_attn_norm=True, eps=1e-6, rope_max_seq_len=1024, attn_mode="flex")


def make(work):
    from safetensors.torch import save_file
    from modules.model import WanTransformer3DModel
    torch.manual_seed(0)
    model = WanTransformer3DModel(**TINY)
    model.save_pretrained(os.path.join(work, "base", "transformer"), safe_serialization=True)

    root = os.path.join(work, "pack")
    os.makedirs(os.path.join(root, "rows"), exist_ok=True)
    g = torch.Generator().manual_seed(1)
    save_file({"text_emb": torch.randn(512, 64, generator=g).bfloat16()},
              os.path.join(root, "empty_emb.safetensors"))
    lines = []
    for i in range(12):
        F = 2
        clip = {
            "latents": torch.randn(48, F, 4, 4, generator=g).bfloat16(),
            "text_emb": torch.randn(512, 64, generator=g).bfloat16(),
            "actions": torch.randn(30, F, 16, 1, generator=g),
            "actions_mask": (torch.rand(30, F, 16, 1, generator=g) > 0.2),
        }
        rel = f"rows/r{i:03d}.safetensors"
        save_file(clip, os.path.join(root, rel))
        with open(os.path.join(root, rel), "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        lines.append({"row_id": f"r{i:03d}", "split": "eval" if i >= 8 else "train", "files": [rel],
                      "bucket": "tiny", "latent_shape": [48, F, 4, 4], "action_shape": [30, F, 16, 1],
                      "seq_len_unpadded": 2 * (F * 2 * 2 + F * 16), "sha256": [sha]})
    with open(os.path.join(root, "MANIFEST.jsonl"), "w") as f:
        for line in lines:
            f.write(json.dumps(line) + "\n")
    print("made", work)


def _dense_block_mask(mask_mod, B, H, Q_LEN, KV_LEN, device="cpu", **_kwargs):
    """The trainer's mask_mod evaluated on every (q, kv) pair: bool [Q_LEN, KV_LEN]."""
    q_idx = torch.arange(Q_LEN, device=device)[:, None]
    kv_idx = torch.arange(KV_LEN, device=device)[None, :]
    zero = torch.zeros(1, dtype=torch.int64, device=device)
    return mask_mod(zero, zero, q_idx, kv_idx).bool()


def _dense_flex_attn(q, k, v, block_mask=None, **_kwargs):
    """Masked SDPA with flex_attention semantics: a query with no allowed key outputs zeros."""
    sdpa = torch.nn.functional.scaled_dot_product_attention
    if block_mask is None:
        return sdpa(q, k, v)
    has_key = block_mask.any(dim=-1, keepdim=True)
    # SDPA returns NaN for an all-False row, so open those rows and zero them afterwards.
    out = sdpa(q, k, v, attn_mask=block_mask | ~has_key)
    return torch.where(has_key, out, torch.zeros_like(out))


def _flex_cpu_backward_ok():
    from torch.nn.attention.flex_attention import flex_attention
    x = torch.zeros(1, 1, 4, 4, requires_grad=True)
    try:
        flex_attention(x, x, x).sum().backward()
    except NotImplementedError:
        return False
    return True


def train(argv):
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    from modules import model as model_mod
    if _flex_cpu_backward_ok():
        model_mod.FlexAttnFunc.flex_attn = flex_attention
        # Same mask_mod, built eagerly (_compile=True has no working CPU inductor path either).
        model_mod.FlexAttnFunc.compiled_create_block_mask = (
            lambda *a, **k: create_block_mask(*a, **{**k, "_compile": False}))
    else:
        # torch >= 2.11 refuses flex_attention backward on CPU; check_standin() pins equality.
        model_mod.FlexAttnFunc.flex_attn = _dense_flex_attn
        model_mod.FlexAttnFunc.compiled_create_block_mask = _dense_block_mask
    import train as train_mod
    sys.argv = ["train.py"] + argv
    train_mod.init_logger()
    train_mod.main()


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def steps(path):
    return {r["step"]: r for r in read_jsonl(path) if r["record"] == "train_step"}


def check_standin(tol=1e-5):
    """The dense stand-in must equal torch's eager flex_attention under the trainer's masks
    (padding rows included): forward always, gradients where torch allows CPU backward."""
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    from modules.model import FlexAttnFunc
    backward = _flex_cpu_backward_ok()
    worst = 0.0
    for case, window in enumerate((0, 2, 64)):
        g = torch.Generator().manual_seed(case)
        L, real, KV_TEXT = 256, 256 - 16 * case, 128
        ids = [torch.randint(0, hi, (real,), generator=g) for hi in (2, 9, 2)]
        ids[0] = ids[0].sort().values
        seq, frame, noise = [torch.nn.functional.pad(t, (0, L - real), value=-1) for t in ids]
        text_seq = torch.arange(2)[:, None].expand(-1, KV_TEXT // 2).flatten()
        for mod, kv_len in ((FlexAttnFunc._get_mask_mod(seq, frame, noise, window), L),
                            (FlexAttnFunc._get_cross_mask_mod(seq, text_seq), KV_TEXT)):
            q = torch.randn(1, 2, L, 24, generator=g, requires_grad=True)
            k = torch.randn(1, 2, kv_len, 24, generator=g, requires_grad=True)
            v = torch.randn(1, 2, kv_len, 24, generator=g, requires_grad=True)
            w = torch.randn(1, 2, L, 24, generator=g)
            dense = _dense_block_mask(mod, 1, 1, L, kv_len)
            block = create_block_mask(mod, 1, 1, L, kv_len, device="cpu", _compile=False)
            got = _dense_flex_attn(q, k, v, block_mask=dense)
            ref = flex_attention(q.detach(), k.detach(), v.detach(), block_mask=block)
            pairs = [(got, ref)]
            if backward:
                ref_out = flex_attention(q, k, v, block_mask=block)
                pairs += zip(torch.autograd.grad((got * w).sum(), (q, k, v)),
                             torch.autograd.grad((ref_out * w).sum(), (q, k, v)))
            for a, b in pairs:
                worst = max(worst, (a - b).abs().max().item())
            assert (got[..., ~dense.any(-1), :] == 0).all()
    assert worst <= tol, ("dense stand-in != flex_attention", worst)
    return worst, backward


def check(work):
    worst, backward = check_standin()
    print(f"stand-in vs eager flex_attention: max abs diff {worst:.2e} "
          f"({'forward + gradients' if backward else 'forward only'})")
    a = os.path.join(work, "runA", "metrics", "train_metrics.jsonl")
    a2 = os.path.join(work, "runA2", "metrics", "train_metrics.jsonl")
    b = os.path.join(work, "runB", "metrics", "train_metrics.jsonl")
    sa, sa2, sb = steps(a), steps(a2), steps(b)
    keys = ("latent_loss", "action_loss", "grad_norm", "lr", "chunk_size", "window_size", "sample_ids")
    assert sorted(sa) == list(range(6)), sorted(sa)
    for s in range(6):
        for k in keys:
            assert sa[s][k] == sa2[s][k], ("self-run determinism", s, k, sa[s][k], sa2[s][k])
    assert sorted(sb) == [3, 4, 5], sorted(sb)
    for s in (3, 4, 5):
        for k in keys:
            assert sa[s][k] == sb[s][k], ("resume", s, k, sa[s][k], sb[s][k])
    recs = read_jsonl(a)
    meta = recs[0]
    assert meta["record"] == "meta" and meta["schema_version"] == 1, meta
    for k in ("run_id", "git_sha", "seed", "world_size", "device_type", "patch_size", "batch_size",
              "gradient_accumulation_steps", "learning_rate", "warmup_steps", "weight_decay",
              "distinct_buckets", "harness_nonce", "env_lock_sha256", "master_param_dtype",
              "pack_manifest_sha256", "resumed_checkpoint_sha256"):
        assert k in meta, k
    assert meta["master_param_dtype"] == "float32", meta["master_param_dtype"]
    assert meta["distinct_buckets"] == 1, meta["distinct_buckets"]
    audit = [r for r in recs if r["record"] == "dtype_audit"][0]
    assert set(audit["optim_moment_dtypes"]) == {"float32"}, audit
    assert audit["fp8_tensor_count"] == 0
    assert recs[-1]["record"] == "summary", recs[-1]
    assert recs[-1]["oom_events"] == 0, recs[-1]
    ckpt3 = [r for r in recs if r["record"] == "checkpoint" and r["step"] == 3][0]
    res_meta = read_jsonl(b)[0]
    assert res_meta["start_step"] == 3
    assert ckpt3.get("checkpoint_sha256") and res_meta["resumed_checkpoint_sha256"] == ckpt3["checkpoint_sha256"]
    assert meta["run_id"] != read_jsonl(a2)[0]["run_id"]
    for s in range(6):
        for k in ("step_time_s", "tokens", "seq_len", "seq_len_unpadded", "nonfinite", "recompiles",
                  "graph_breaks", "pad_region_grad_norm", "actions_mask_applied"):
            assert k in sa[s], (s, k)
        assert sa[s]["actions_mask_applied"] is True
        assert sa[s]["nonfinite"] == 0

    ev_a = json.load(open(os.path.join(work, "runA", "metrics", "eval_step000006.json")))
    ev_b = json.load(open(os.path.join(work, "runB", "metrics", "eval_step000006.json")))
    assert ev_a["n_rows"] == 4 and ev_a["latent_loss"] == ev_b["latent_loss"] and \
        ev_a["action_loss"] == ev_b["action_loss"], (ev_a["latent_loss"], ev_b["latent_loss"])
    for k in ("device_type", "seed", "run_id", "loss", "eval_seed", "manifest_sha256", "per_row"):
        assert k in ev_a, k

    # Exported transformer loads strictly into an unmodified model with identical keys/dtypes.
    from safetensors.torch import load_file
    from modules.model import WanTransformer3DModel
    exp = os.path.join(work, "runA", "checkpoints", "checkpoint_step_6", "transformer")
    sd = load_file(os.path.join(exp, "diffusion_pytorch_model.safetensors"))
    base = load_file(os.path.join(work, "base", "transformer", "diffusion_pytorch_model.safetensors"))
    assert sorted(sd) == sorted(base), set(sd) ^ set(base)
    assert all(sd[k].shape == base[k].shape for k in sd)
    assert {v.dtype for v in sd.values()} == {torch.bfloat16}
    fresh = WanTransformer3DModel(**TINY)
    missing, unexpected = fresh.load_state_dict(sd, strict=True)
    assert not missing and not unexpected
    reloaded = WanTransformer3DModel.from_pretrained(exp)
    assert reloaded.config.num_layers == 2
    print("CPU SMOKE PASS: determinism, bit-exact resume (steps 3..5 + eval), schema v1, strict reload")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["make", "train", "check"], required=True)
    ap.add_argument("--work", required=True)
    args, rest = ap.parse_known_args()
    if args.phase == "make":
        make(args.work)
    elif args.phase == "train":
        train(rest)
    else:
        check(args.work)
