"""CPU regression tests for TorchTPU hardening fixes (sampler, AC, FSDP, checkpointing, attention, launcher)."""
import importlib.util
import json
import logging
import os
import sys
import tempfile
import time
import types
from pathlib import Path
from unittest import mock

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "wan_va"))

from dataset.pack_dataset import PackDataset  # noqa: E402
from distributed import device as dev_mod  # noqa: E402
from distributed import fsdp as fsdp_mod  # noqa: E402
from distributed import tpu_ac  # noqa: E402
from distributed import tpu_checkpoint as ckpt_mod  # noqa: E402
from modules import tpu_adaln  # noqa: E402
from modules import tpu_rope  # noqa: E402
from modules.model import WanRotaryPosEmbed, WanTransformer3DModel  # noqa: E402
from utils import metrics as lbva_metrics  # noqa: E402
from utils.det import StreamSampler  # noqa: E402


class _TinyDataset(Dataset):
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        return torch.tensor([idx], dtype=torch.int64)


def test_stream_sampler_with_dataloader_workers():
    with tempfile.TemporaryDirectory() as td:
        stream_path = Path(td) / "stream.jsonl"
        rows = [
            {"seed": 0, "step": s, "bucket": "b0", "row_ids": [f"r{s % 4}", f"r{(s + 1) % 4}"]}
            for s in range(5)
        ]
        stream_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        r2i = {f"r{i}": i for i in range(4)}
        sampler = StreamSampler(str(stream_path), r2i, seed=0, rank=0, world_size=2,
                                batch_size=1, grad_accum=1, start_step=0)
        assert len(sampler) == 5
        # With num_workers=2, DataLoader prefetches past step 4; must stop cleanly (no IndexError).
        loader = DataLoader(_TinyDataset(4), batch_size=1, sampler=sampler, num_workers=2)
        seen = [int(b.item()) for b in loader]
        assert seen == [s % 4 for s in range(5)], f"unexpected stream items: {seen}"
    print("PASS test_stream_sampler_with_dataloader_workers")


def test_tpu_ac_block_guards_and_forwarding():
    class _DummyAttnOp:
        self_mask = types.SimpleNamespace(splash=object())

    class _DummyBlock(nn.Module):
        def __init__(self, drop_p=0.0):
            super().__init__()
            self.attn_mode = "tpu_df"
            self.proj = nn.Linear(4, 4)
            self.attn1 = types.SimpleNamespace(
                attn_op=_DummyAttnOp(),
                to_out=[nn.Identity(), nn.Dropout(p=drop_p)],
            )
            self.attn2 = nn.Identity()
            self.ffn = nn.Identity()
            self.std_calls = 0

        def clear_cache(self):
            return "cleared"

        def forward(self, h, e, t, r, update_cache=0, cache_name="pos"):
            self.std_calls += 1
            return self.proj(h)

    raw = _DummyBlock(drop_p=0.0)
    wrapped = tpu_ac.TpuAdaptiveAcBlock(raw, layer_id=0, compile_block=False)

    # __getattr__ forwards submodule attributes and helper methods.
    assert wrapped.attn1 is raw.attn1
    assert wrapped.attn2 is raw.attn2
    assert wrapped.ffn is raw.ffn
    assert wrapped.clear_cache() == "cleared"

    h = torch.randn(1, 20000, 4, dtype=torch.bfloat16, requires_grad=True)
    e = torch.randn(1, 8, 4, dtype=torch.bfloat16)
    t = torch.randn(1, 4, 6, 4, dtype=torch.bfloat16)
    r = torch.randn(1, 20000, 1, 4)
    raw.to(torch.bfloat16)
    spec = (2, 1, 2, 1, 0)

    # 1. LBVA_TPU_USE_SPLASH=0 must bypass _SaveSplashCheckpointFn.
    with mock.patch.dict(os.environ, {"LBVA_TPU_USE_SPLASH": "0"}):
        with mock.patch.object(tpu_ac._SaveSplashCheckpointFn, "apply", side_effect=AssertionError("must not call")):
            y = wrapped(h, e, t, r, cache_name=spec)
            assert y.shape == h.shape
            assert raw.std_calls >= 1

    # 2. Frozen inputs (requires_grad=False) must bypass _SaveSplashCheckpointFn.
    h_frozen = h.detach()
    with mock.patch.dict(os.environ, {"LBVA_TPU_USE_SPLASH": "1"}):
        with mock.patch.object(tpu_ac._SaveSplashCheckpointFn, "apply", side_effect=AssertionError("must not call")):
            y = wrapped(h_frozen, e, t, r, cache_name=spec)
            assert y.shape == h.shape

    # 3. Non-zero dropout on attn1.to_out[1] must bypass _SaveSplashCheckpointFn.
    raw_drop = _DummyBlock(drop_p=0.1).to(torch.bfloat16)
    wrapped_drop = tpu_ac.TpuAdaptiveAcBlock(raw_drop, layer_id=0, compile_block=False)
    with mock.patch.dict(os.environ, {"LBVA_TPU_USE_SPLASH": "1"}):
        with mock.patch.object(tpu_ac._SaveSplashCheckpointFn, "apply", side_effect=AssertionError("must not call")):
            y = wrapped_drop(h, e, t, r, cache_name=spec)
            assert y.shape == h.shape
    print("PASS test_tpu_ac_block_guards_and_forwarding")


def test_fsdp_120_compile_guard():
    dummy_model = types.SimpleNamespace(blocks=[nn.Linear(2, 2)])
    with mock.patch.dict(os.environ, {
        "LBVA_DEVICE": "tpu",
        "LBVA_TPU_FSDP": "120",
        "LBVA_TPU_COMPILE": "inside_ac",
    }):
        try:
            fsdp_mod.shard_model(dummy_model)
            raise AssertionError("expected ValueError for LBVA_TPU_FSDP=120 with compile enabled")
        except ValueError as exc:
            assert "LBVA_TPU_FSDP=120" in str(exc)
    print("PASS test_fsdp_120_compile_guard")


def test_strip_wrapper_prefixes():
    assert ckpt_mod.strip_wrapper_prefixes("blocks.0._block.attn1.to_q.weight") == "blocks.0.attn1.to_q.weight"
    assert ckpt_mod.strip_wrapper_prefixes(
        "_fsdp_wrapped_module._checkpoint_wrapped_module._orig_mod.module.proj.bias"
    ) == "proj.bias"
    # Segment-exact matching must not corrupt parameter names containing "_block" or "module".
    assert ckpt_mod.strip_wrapper_prefixes("blocks.0.res_block.weight") == "blocks.0.res_block.weight"
    assert ckpt_mod.strip_wrapper_prefixes("submodule.conv_block.bias") == "submodule.conv_block.bias"
    print("PASS test_strip_wrapper_prefixes")


def test_tpu_checkpoint_weights_only_roundtrip_and_err_fastfail():
    class _ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(4, 4)
            self.config = {"in_channels": 4, "attn_mode": "tpu_df", "_name_or_path": "/tmp/x"}

        def forward(self, x):
            return self.lin(x)

    log = logging.getLogger("test_tpu_ckpt")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        stage_root = root / "stage"
        save_dir = root / "ckpts"

        def _make_trainer(save_training_state=True, world_size=1):
            m = _ToyModel()
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: 1.0)
            # Run 1 step so AdamW state is populated.
            x = torch.randn(2, 4)
            m(x).sum().backward()
            opt.step()
            opt.zero_grad()
            records = []
            writer = types.SimpleNamespace(write=records.append)
            cfg = types.SimpleNamespace(
                rank=0, world_size=world_size, save_training_state=save_training_state,
            )
            tr = types.SimpleNamespace(
                config=cfg, step=7, start_step=0, seed=42, sample_order="det_v1",
                run_id="r0", git_sha="abc", save_dir=save_dir,
                transformer=m, optimizer=opt, lr_scheduler=sched,
                device=torch.device("cpu"), metrics_writer=writer,
                resumed_checkpoint_sha256=None,
                _build_loader=lambda start_step: setattr(tr, "_loaded_cursor", start_step),
            )
            return tr, records

        with mock.patch.dict(os.environ, {"LBVA_TPU_CKPT_STAGE_DIR": str(stage_root)}):
            with mock.patch.object(ckpt_mod, "get_model_state_dict", side_effect=lambda m, options=None: m.state_dict()):
                # 1. Weights-only save (save_training_state=False) must NOT write meta.json or .metadata.
                tr_wo, recs_wo = _make_trainer(save_training_state=False)
                ckpt_mod.save_checkpoint_tpu(tr_wo, lbva_metrics, log)
                ckpt_mod.poll_async_saves(tr_wo, wait=True)
                wo_dir = save_dir / "checkpoint_step_7"
                assert (wo_dir / "transformer" / "diffusion_pytorch_model.safetensors").is_file()
                assert (wo_dir / "transformer" / "config.json").is_file()
                assert not (wo_dir / "meta.json").exists()
                assert not (wo_dir / "training_state" / ".metadata").exists()
                assert len(recs_wo) == 1 and recs_wo[0]["checkpoint_sha256"] is None
                # Resuming from weights-only dir must warn and return cleanly (no FileNotFoundError).
                ckpt_mod.load_training_state_tpu(tr_wo, str(wo_dir), lbva_metrics, log)
                assert tr_wo.start_step == 0
                # Stage dir must be cleaned up.
                assert list(stage_root.iterdir()) == []

                # 2. Full state save + bit-exact load round-trip.
                tr_full, recs_full = _make_trainer(save_training_state=True)
                tr_full.step = 11
                orig_w = tr_full.transformer.lin.weight.detach().clone()
                ckpt_mod.save_checkpoint_tpu(tr_full, lbva_metrics, log)
                ckpt_mod.poll_async_saves(tr_full, wait=True)
                full_dir = save_dir / "checkpoint_step_11"
                assert (full_dir / "meta.json").is_file()
                assert (full_dir / "training_state" / ".metadata").is_file()
                assert (full_dir / "training_state" / "rank0.pt").is_file()
                assert recs_full[0]["checkpoint_sha256"] is not None

                tr_res, _ = _make_trainer(save_training_state=True)
                tr_res.step = 0
                with torch.no_grad():
                    tr_res.transformer.lin.weight.zero_()
                ckpt_mod.load_training_state_tpu(tr_res, str(full_dir), lbva_metrics, log)
                assert tr_res.step == 11 and tr_res._loaded_cursor == 11
                assert torch.equal(tr_res.transformer.lin.weight, orig_w)

                # 3. Remote rank error (.err_r1) must abort rank 0 immediately (not hang 1800s).
                tr_err, _ = _make_trainer(save_training_state=True, world_size=2)
                tr_err.step = 13
                err_dir = save_dir / "checkpoint_step_13" / "training_state"
                err_dir.mkdir(parents=True, exist_ok=True)
                (err_dir / ".err_r1").write_text("OSError: disk full\n")
                t0 = time.perf_counter()
                ckpt_mod.save_checkpoint_tpu(tr_err, lbva_metrics, log)
                try:
                    ckpt_mod.poll_async_saves(tr_err, wait=True)
                    raise AssertionError("expected RuntimeError from remote .err_r1")
                except RuntimeError as exc:
                    elapsed = time.perf_counter() - t0
                    assert "disk full" in str(exc), f"unexpected error: {exc}"
                    assert elapsed < 5.0, f"error propagation took too long: {elapsed:.2f}s"
    print("PASS test_tpu_checkpoint_weights_only_roundtrip_and_err_fastfail")


def test_tpu_attention_torch_modes_and_register_fake():
    fake_registry = {}

    class _MockOp:
        def __init__(self, name, fn):
            self.name = name
            self.fn = fn
            self.fake_fn = None

        def register_fake(self, f):
            self.fake_fn = f
            fake_registry[self.name] = f
            return f

        def __call__(self, *args, **kwargs):
            if self.name == "lbva::df_tokamax_masks":
                q_codes, p_qi, p_kvi, window, bq, bkv = args
                p = p_qi.shape[0]
                return (
                    torch.zeros((p, bq, bkv), dtype=torch.int8, device=q_codes.device),
                    torch.zeros((p, bkv, bq), dtype=torch.int8, device=q_codes.device),
                )
            if self.name == "lbva::df_splash_masks":
                q_codes, p_qi, p_kvi, window, bq, bkv = args
                p = p_qi.shape[0]
                return (
                    torch.zeros((p, bq, bkv), dtype=torch.bool, device=q_codes.device),
                    torch.zeros((p, bkv, bq), dtype=torch.bool, device=q_codes.device),
                )
            return self.fn(*args, **kwargs)

    def _mock_jax_op(name):
        def _dec(fn):
            return _MockOp(name, fn)
        return _dec

    stub_jax = types.ModuleType("jax")
    stub_jax.Array = object
    stub_tk = types.ModuleType("modules.tpu_attention_kernel")
    stub_tpu = types.SimpleNamespace(pallas=types.SimpleNamespace(jax_op=_mock_jax_op))

    orig_tpu = getattr(torch, "tpu", None)
    sys.modules.pop("modules.tpu_attention_torch", None)
    with mock.patch.dict(sys.modules, {"jax": stub_jax, "modules.tpu_attention_kernel": stub_tk}):
        torch.tpu = stub_tpu
        try:
            import modules.tpu_attention_torch as tat
        finally:
            if orig_tpu is None:
                delattr(torch, "tpu")
            else:
                torch.tpu = orig_tpu

    # All 8 @jax_op registrations must have analytical register_fake callbacks.
    expected_ops = {
        "lbva::df_attn_fwd", "lbva::df_attn_bwd",
        "lbva::df_splash_masks", "lbva::df_splash_fwd", "lbva::df_splash_bwd",
        "lbva::df_tokamax_masks", "lbva::df_tokamax_fwd", "lbva::df_tokamax_bwd",
    }
    assert set(fake_registry) == expected_ops, f"missing fakes: {expected_ops - set(fake_registry)}"

    # Spot-check fake output shapes/dtypes.
    q = torch.empty(4, 512, 64, dtype=torch.bfloat16)
    k = torch.empty(4, 512, 64, dtype=torch.bfloat16)
    v = torch.empty(4, 512, 64, dtype=torch.bfloat16)
    dummy = torch.empty(1, dtype=torch.int32)
    out_f, lse_f = fake_registry["lbva::df_tokamax_fwd"](
        q, k, v, dummy, dummy, dummy, dummy, dummy, dummy, dummy, 512, 512, 512, 0.125, True, False
    )
    assert out_f.shape == (4, 512, 64) and out_f.dtype == torch.bfloat16
    assert lse_f.shape == (4, 512) and lse_f.dtype == torch.float32
    pb_f, pbt_f = fake_registry["lbva::df_tokamax_masks"](dummy, torch.empty(16, dtype=torch.int32), dummy, dummy, 512, 512)
    assert pb_f.shape == (16, 512, 512) and pb_f.dtype == torch.int8
    assert pbt_f.shape == (16, 512, 512) and pbt_f.dtype == torch.int8

    # Dense FP32 short sequence (L <= 4096): splash must be None and sched must be None.
    tat.TpuDfAttnFunc._mask_cache.clear()
    lat_short = (1, 48, 2, 4, 4)
    act_short = (1, 30, 2, 2, 1)
    total_s = 2 * (4 * 2 + 2 * 2)  # 24
    pad_s = (512 - total_s % 512) % 512
    tat.TpuDfAttnFunc.init_mask(lat_short, act_short, pad_s, 1, 4, (1, 2, 2), torch.device("cpu"))
    assert tat.TpuDfAttnFunc.self_mask.splash is None
    assert tat.TpuDfAttnFunc.self_mask.sched is None

    # Long sequence (L = 8192 > 4096) with LBVA_TPU_USE_SPLASH=1: builds splash, skips eager sched,
    # and ensure_legacy_sched() builds fresh sched on demand.
    lat_long = (1, 48, 30, 24, 20)
    act_long = (1, 30, 30, 16, 1)
    raw_l = 30 * 120 * 2 + 30 * 16 * 2  # 8160
    pad_l = 8192 - raw_l
    with mock.patch.dict(os.environ, {"LBVA_TPU_USE_SPLASH": "1", "LBVA_TPU_SPLASH_BACKEND": "tokamax"}):
        tat.TpuDfAttnFunc.init_mask(lat_long, act_long, pad_l, 2, 16, (1, 2, 2), torch.device("cpu"))
        dm = tat.TpuDfAttnFunc.self_mask
        assert dm.splash is not None and dm.sched is None
        dm.ensure_legacy_sched()
        assert dm.sched is not None and dm.sched_t is not None and not dm._legacy_stale
        # Next step updates in-place and marks legacy stale; ensure_legacy_sched refreshes it.
        tat.TpuDfAttnFunc.init_mask(lat_long, act_long, pad_l, 1, 4, (1, 2, 2), torch.device("cpu"))
        assert dm._legacy_stale
        dm.ensure_legacy_sched()
        assert not dm._legacy_stale

    # LBVA_TPU_USE_SPLASH=0 must NOT build splash and must populate sched cleanly.
    with mock.patch.dict(os.environ, {"LBVA_TPU_USE_SPLASH": "0"}):
        tat.TpuDfAttnFunc.init_mask(lat_long, act_long, pad_l, 2, 16, (1, 2, 2), torch.device("cpu"))
        assert tat.TpuDfAttnFunc.self_mask.splash is None
        assert tat.TpuDfAttnFunc.self_mask.sched is not None

    # Eval mode (torch.no_grad()) must NOT insert unseen keys into _mask_cache.
    cache_before = set(tat.TpuDfAttnFunc._mask_cache.keys())
    with torch.no_grad():
        lat_eval = (1, 48, 4, 4, 4)
        act_eval = (1, 30, 4, 2, 1)
        pad_e = (512 - 48 % 512) % 512
        with mock.patch.dict(os.environ, {"LBVA_TPU_DENSE_F32_MAX_LEN": "0", "LBVA_TPU_USE_SPLASH": "0"}):
            tat.TpuDfAttnFunc.init_mask(lat_eval, act_eval, pad_e, 1, 4, (1, 2, 2), torch.device("cpu"))
    assert set(tat.TpuDfAttnFunc._mask_cache.keys()) == cache_before

    # _dense_self_attn_f32: all-False mask row (e.g. noisy token with negative window) and pad row -> exact 0.
    q_d = torch.randn(2, 4, 8, requires_grad=True)
    k_d = torch.randn(2, 4, 8, requires_grad=True)
    v_d = torch.randn(2, 4, 8, requires_grad=True)
    # Token 0: clean seq=0 frame=0; Token 1: noisy seq=0 frame=0; Token 2: clean seq=1 frame=0; Token 3: pad (0)
    # With window=-1, NO pair passes |d| <= -1, so EVERY row has an all-False mask!
    codes = torch.tensor([(1 << 20) | (1 << 1) | 1, (1 << 20) | (1 << 1) | 0, (2 << 20) | (1 << 1) | 1, 0], dtype=torch.int32)
    out_d = tat._dense_self_attn_f32(q_d, k_d, v_d, codes, torch.tensor([-1], dtype=torch.int32), 0.25)
    assert torch.equal(out_d, torch.zeros_like(out_d)), "all-False rows must output exact 0"
    out_d.sum().backward()
    assert torch.equal(q_d.grad, torch.zeros_like(q_d.grad))
    assert torch.equal(v_d.grad, torch.zeros_like(v_d.grad))
    print("PASS test_tpu_attention_torch_modes_and_register_fake")


def test_launcher_device_and_misc_guards():
    spec = importlib.util.spec_from_file_location("train_tpu", str(REPO_ROOT / "tpu_scripts" / "train_tpu.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert mod._format_host_port("::1", 29511) == "[::1]:29511"
    assert mod._format_host_port("fd00::10", 29600) == "[fd00::10]:29600"
    assert mod._format_host_port("[fd00::10]", 29600) == "[fd00::10]:29600"
    assert mod._format_host_port("worker-0.job", 29600) == "worker-0.job:29600"
    assert mod._format_host_port("10.0.0.1", 29600) == "10.0.0.1:29600"

    # Explicit TORCH_TPU_TOPOLOGY bypasses TOPOLOGY dict lookup cleanly.
    with mock.patch.dict(os.environ, {"TORCH_TPU_TOPOLOGY": "2,2,2,2"}, clear=False):
        assert mod._resolve_topology_str("custom_topo") == "2,2,2,2"
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("TORCH_TPU_TOPOLOGY", None)
        assert mod._resolve_topology_str("2x4x4") == "2,4,4,2"
        try:
            mod._resolve_topology_str("unknown_topo")
            raise AssertionError("expected SystemExit")
        except SystemExit as exc:
            assert "TORCH_TPU_TOPOLOGY" in str(exc)

    # _local_index returns 0 for TPU even when WORLD_SIZE=1.
    with mock.patch.dict(os.environ, {"LBVA_DEVICE": "tpu", "WORLD_SIZE": "1"}):
        assert dev_mod.device_type() == "tpu"
        assert dev_mod._local_index(3) == 0

    # WanTransformer3DModel.forward(..., train_mode=False) rejects attn_mode='tpu_df' cleanly.
    dummy_m = types.SimpleNamespace(blocks=[types.SimpleNamespace(attn_mode="tpu_df")])
    try:
        WanTransformer3DModel.forward(dummy_m, {}, train_mode=False)
        raise AssertionError("expected NotImplementedError")
    except NotImplementedError as exc:
        assert "tpu_df" in str(exc)

    # Real RoPE with CPU grid_id + explicit target_device works cleanly.
    rope = WanRotaryPosEmbed(128, (1, 2, 2), 128)
    grid = torch.zeros(1, 4, 8, dtype=torch.int64)
    cs = tpu_rope.forward_real_rope(rope, grid, target_device=torch.device("cpu"))
    assert cs.shape == (1, 8, 128) and not cs.is_complex()

    # tpu_adaln skips tail checkpointing under torch.no_grad().
    with mock.patch.dict(os.environ, {"LBVA_TPU_CKPT_TAIL_MIN_LEN": "4"}):
        with mock.patch.object(tpu_adaln, "checkpoint", side_effect=AssertionError("must not checkpoint under no_grad")):
            class _MiniBlk(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.scale_shift_table = nn.Parameter(torch.zeros(1, 6, 8))
                    self.norm1 = nn.LayerNorm(8)
                    self.norm2 = nn.LayerNorm(8)
                    self.norm3 = nn.LayerNorm(8)
                    self.attn1 = lambda q, k, v, r, **kw: q
                    self.attn2 = lambda q, k, v, r, **kw: q
                    self.ffn = nn.Linear(8, 8)
            blk = _MiniBlk()
            with torch.no_grad():
                out = tpu_adaln.transformer_block_forward(
                    blk, torch.randn(1, 8, 8), torch.randn(1, 4, 8),
                    torch.zeros(1, 4, 6, 8), None, (2, 2, 2, 2, 0),
                )
                assert out.shape == (1, 8, 8)

    # PackDataset raises ValueError on mismatched files/sha256 counts (strict=True).
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        (p / "MANIFEST.jsonl").write_text(
            json.dumps({"row_id": "r0", "split": "train", "files": ["a.safetensors", "b.safetensors"], "sha256": ["only_one"]}) + "\n"
        )
        ds = PackDataset(str(p), split="train")
        try:
            _ = ds[0]
            raise AssertionError("expected ValueError for mismatched files/sha256")
        except ValueError:
            pass
    print("PASS test_launcher_device_and_misc_guards")


def main():
    test_stream_sampler_with_dataloader_workers()
    test_tpu_ac_block_guards_and_forwarding()
    test_fsdp_120_compile_guard()
    test_strip_wrapper_prefixes()
    test_tpu_checkpoint_weights_only_roundtrip_and_err_fastfail()
    test_tpu_attention_torch_modes_and_register_fake()
    test_launcher_device_and_misc_guards()
    print("ALL TPU HARDENING TESTS PASSED")


if __name__ == "__main__":
    main()
