# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
"""Async /dev/shm snapshot + background GCS checkpointing and bit-exact resume for TPU FSDP2.

Blocking phase:
  1. Synchronize TPU stream.
  2. All-gather full BF16 model weights to rank 0 CPU RAM via get_model_state_dict (stripping
     any FSDP2 / checkpoint_wrapper / torch.compile wrapper segments so exported safetensors
     matches unmodified upstream WanTransformer3DModel with strict=True).
  3. Copy each rank's local fp32 master weight shards and fp32 AdamW moments to CPU RAM.
  4. Write meta.json and training_state/.metadata into local /dev/shm staging so
     checkpoint_sha256 is deterministic immediately.
  5. Stop blocking_save_s timer and return to training immediately.

Background phase (daemon=False worker thread per rank):
  - Writes sharded rank{r}.pt, rng/rank{r}.pt, and (rank 0) diffusion_pytorch_model.safetensors
    + config.json to /dev/shm, then copies them cleanly into checkpoint_dir (which may be gcsfuse).
  - Rank 0 waits for all world_size rank completion markers to record exact total_save_s.
  - Main thread logs completed record=='checkpoint' entries (thread-safe) and flushes before exit.
"""
import atexit
import json
import os
import shutil
import threading
import time
import warnings
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
from torch.distributed.tensor import DTensor

from .device import synchronize


WRAPPER_SEGMENTS = frozenset((
    "_fsdp_wrapped_module",
    "_checkpoint_wrapped_module",
    "_block",
    "_orig_mod",
    "module",
))

_ACTIVE_STAGE_DIRS = set()
_STAGE_LOCK = threading.Lock()


def _cleanup_stage_dirs():
    with _STAGE_LOCK:
        dirs = list(_ACTIVE_STAGE_DIRS)
        _ACTIVE_STAGE_DIRS.clear()
    for d in dirs:
        shutil.rmtree(d, ignore_errors=True)


atexit.register(_cleanup_stage_dirs)


def strip_wrapper_prefixes(key: str) -> str:
    return ".".join(part for part in key.split(".") if part not in WRAPPER_SEGMENTS)


def _copy_atomic(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".tmp_{dst.name}_{os.getpid()}"
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def _get_tpu_rng_state():
    try:
        acc_rng = getattr(getattr(torch, "accelerator", None), "random", None)
        if acc_rng is not None and hasattr(acc_rng, "get_rng_state"):
            return acc_rng.get_rng_state()
        if hasattr(torch, "tpu") and hasattr(torch.tpu, "get_rng_state"):
            return torch.tpu.get_rng_state()
    except Exception as exc:
        warnings.warn(f"Failed to capture TPU RNG state: {exc}", RuntimeWarning, stacklevel=2)
    return None


def _set_tpu_rng_state(state):
    if state is None:
        return
    try:
        acc_rng = getattr(getattr(torch, "accelerator", None), "random", None)
        if acc_rng is not None and hasattr(acc_rng, "set_rng_state"):
            acc_rng.set_rng_state(state)
            return
        if hasattr(torch, "tpu") and hasattr(torch.tpu, "set_rng_state"):
            torch.tpu.set_rng_state(state)
    except Exception as exc:
        warnings.warn(f"Failed to restore TPU RNG state: {exc}", RuntimeWarning, stacklevel=2)


def poll_async_saves(trainer, wait: bool = False):
    """Emit metrics records for completed background checkpoint syncs; optionally block until all finish."""
    pending = getattr(trainer, "_tpu_async_saves", None)
    if not pending:
        return
    still_running = []
    for item in pending:
        th = item["thread"]
        if wait:
            th.join()
        if th.is_alive():
            still_running.append(item)
            continue
        if item["error"] is not None:
            raise RuntimeError(f"async TPU checkpoint save failed at step {item['step']}: {item['error']}") from item["error"]
        if not item["logged"]:
            item["logged"] = True
            if trainer.config.rank == 0:
                trainer.metrics_writer.write({
                    "record": "checkpoint",
                    "step": item["step"],
                    "path": str(item["checkpoint_dir"]),
                    "checkpoint_sha256": item["checkpoint_sha256"],
                    "blocking_save_s": item["blocking_save_s"],
                    "total_save_s": item["total_save_s"],
                })
    trainer._tpu_async_saves = still_running
    if wait and dist.is_initialized():
        dist.barrier()


def save_checkpoint_tpu(trainer, lbva_metrics, logger):
    """Snapshot model + optimizer state to CPU RAM, then persist to /dev/shm and sync to save_dir asynchronously."""
    poll_async_saves(trainer, wait=True)

    t0 = time.perf_counter()
    rank = trainer.config.rank
    world_size = trainer.config.world_size
    step = trainer.step
    checkpoint_dir = trainer.save_dir / f"checkpoint_step_{step}"
    stage_root = Path(os.environ.get("LBVA_TPU_CKPT_STAGE_DIR", "/dev/shm/lbva_ckpt_stage"))
    stage_dir = stage_root / f"step_{step}_r{rank}_pid{os.getpid()}"
    save_state = getattr(trainer.config, "save_training_state", True)

    synchronize()

    # 1. Gather unsharded BF16 weights on rank 0 CPU for clean upstream-compatible safetensors export.
    t_g0 = time.perf_counter()
    full_sd = get_model_state_dict(
        trainer.transformer,
        options=StateDictOptions(full_state_dict=True, cpu_offload=True),
    )
    t_gather = time.perf_counter() - t_g0
    state_dict_bf16 = None
    param_meta = None
    if rank == 0:
        state_dict_bf16 = {}
        param_meta = {}
        for raw_k, v in full_sd.items():
            k = strip_wrapper_prefixes(raw_k)
            t = v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            state_dict_bf16[k] = t
            param_meta[k] = [list(t.shape), str(t.dtype)]
    del full_sd

    # 2. Copy each rank's local fp32 master shards and fp32 AdamW state to CPU RAM.
    t_l0 = time.perf_counter()
    local_model = None
    local_optim = None
    rng_state = None
    if save_state:
        local_model = {}
        local_optim = {}
        for raw_name, p in trainer.transformer.named_parameters():
            name = strip_wrapper_prefixes(raw_name)
            t_loc = p.to_local() if hasattr(p, "to_local") else p
            local_model[name] = t_loc.detach().to(device="cpu", copy=True)
            st = trainer.optimizer.state.get(p)
            if st:
                s_out = {}
                for sk, sv in st.items():
                    if torch.is_tensor(sv):
                        is_dt = hasattr(sv, "to_local")
                        sv_loc = sv.to_local() if is_dt else sv
                        s_out[sk] = {
                            "tensor": sv_loc.detach().to(device="cpu", copy=True),
                            "is_dtensor": is_dt,
                            "is_cpu": (sv.device.type == "cpu"),
                        }
                    else:
                        s_out[sk] = {"value": sv}
                local_optim[name] = s_out
        rng_state = {"cpu": torch.get_rng_state()}
        tpu_rng = _get_tpu_rng_state()
        if tpu_rng is not None:
            rng_state["tpu"] = tpu_rng
    t_local = time.perf_counter() - t_l0

    # 3. Prepare deterministic metadata in local /dev/shm staging so checkpoint_sha256 is known now.
    meta_bytes = None
    ts_meta_bytes = None
    config_bytes = None
    ckpt_sha = None
    same_dir = stage_dir.resolve() == checkpoint_dir.resolve()
    if rank == 0:
        stage_dir.mkdir(parents=True, exist_ok=True)
        if not same_dir:
            with _STAGE_LOCK:
                _ACTIVE_STAGE_DIRS.add(stage_dir)
        config_dict = dict(trainer.transformer.config)
        config_dict.pop("_name_or_path", None)
        config_dict["attn_mode"] = "flex"
        config_bytes = (json.dumps(config_dict, indent=2) + "\n").encode("utf-8")

        # Pre-create target subdirectories on rank 0 before the barrier so worker threads on
        # all hosts do not race mkdir() over gcsfuse/NFS.
        (checkpoint_dir / "transformer").mkdir(parents=True, exist_ok=True)
        if save_state:
            (stage_dir / "training_state").mkdir(parents=True, exist_ok=True)
            (checkpoint_dir / "training_state").mkdir(parents=True, exist_ok=True)
            (checkpoint_dir / "rng").mkdir(parents=True, exist_ok=True)
            meta = {
                "step": step,
                "data_cursor_step": step,
                "seed": trainer.seed,
                "lr_scheduler": trainer.lr_scheduler.state_dict(),
                "world_size": world_size,
                "sample_order": trainer.sample_order,
                "run_id": trainer.run_id,
                "git_sha": trainer.git_sha,
                "format": "tpu_sharded_v1",
                "has_training_state": True,
            }
            meta_bytes = (json.dumps(meta, indent=2, default=str) + "\n").encode("utf-8")
            ts_meta = {
                "format": "tpu_sharded_v1",
                "world_size": world_size,
                "step": step,
                "num_tensors": len(param_meta),
                "tensors": {k: param_meta[k] for k in sorted(param_meta)},
            }
            ts_meta_bytes = (json.dumps(ts_meta, indent=2, sort_keys=True) + "\n").encode("utf-8")
            (stage_dir / "meta.json").write_bytes(meta_bytes)
            (stage_dir / "training_state" / ".metadata").write_bytes(ts_meta_bytes)
            ckpt_sha = lbva_metrics.checkpoint_sha256(stage_dir)

    if dist.is_initialized():
        dist.barrier()

    blocking_s = time.perf_counter() - t0
    if rank == 0:
        logger.info(
            f"[tpu_ckpt] step={step} blocking snapshot done in {blocking_s:.2f}s "
            f"(gather={t_gather:.2f}s, local={t_local:.2f}s, sha={ckpt_sha[:12] if ckpt_sha else None}); "
            f"launching async sync to {checkpoint_dir}"
        )

    item = {
        "step": step,
        "checkpoint_dir": checkpoint_dir,
        "checkpoint_sha256": ckpt_sha,
        "blocking_save_s": blocking_s,
        "total_save_s": None,
        "error": None,
        "logged": False,
        "thread": None,
    }

    if not same_dir:
        with _STAGE_LOCK:
            _ACTIVE_STAGE_DIRS.add(stage_dir)

    def _bg_worker():
        ts_dir = checkpoint_dir / "training_state"
        try:
            if save_state:
                (stage_dir / "training_state").mkdir(parents=True, exist_ok=True)
                (stage_dir / "rng").mkdir(parents=True, exist_ok=True)
                shard_local = stage_dir / "training_state" / f"rank{rank}.pt"
                torch.save({"model": local_model, "optim": local_optim}, shard_local)
                rng_local = stage_dir / "rng" / f"rank{rank}.pt"
                torch.save(rng_state, rng_local)
                if not same_dir:
                    shutil.copyfile(shard_local, ts_dir / f"rank{rank}.pt")
                    shutil.copyfile(rng_local, checkpoint_dir / "rng" / f"rank{rank}.pt")
                (ts_dir / f".done_r{rank}").write_text("ok\n")

            if rank == 0:
                tf_stage = stage_dir / "transformer"
                tf_stage.mkdir(parents=True, exist_ok=True)
                st_local = tf_stage / "diffusion_pytorch_model.safetensors"
                save_file(state_dict_bf16, str(st_local))
                cfg_local = tf_stage / "config.json"
                cfg_local.write_bytes(config_bytes)
                if not same_dir:
                    shutil.copyfile(st_local, checkpoint_dir / "transformer" / "diffusion_pytorch_model.safetensors")
                    shutil.copyfile(cfg_local, checkpoint_dir / "transformer" / "config.json")
                    if save_state:
                        _copy_atomic(stage_dir / "training_state" / ".metadata", ts_dir / ".metadata")
                if save_state:
                    deadline = time.perf_counter() + 1800.0
                    expected = {f".done_r{r}" for r in range(world_size)}
                    while time.perf_counter() < deadline:
                        try:
                            entries = set(os.listdir(ts_dir))
                        except OSError:
                            entries = set()
                        err_files = sorted(name for name in entries if name.startswith(".err_r"))
                        if err_files:
                            details = []
                            for ef in err_files[:4]:
                                try:
                                    details.append(f"{ef}: {(ts_dir / ef).read_text().strip()}")
                                except OSError:
                                    details.append(ef)
                            raise RuntimeError(f"remote rank checkpoint save failed: {'; '.join(details)}")
                        if expected.issubset(entries):
                            break
                        time.sleep(0.5)
                    else:
                        entries = set(os.listdir(ts_dir)) if ts_dir.exists() else set()
                        missing = sorted(expected - entries)
                        raise TimeoutError(f"timed out waiting for rank checkpoint shards: {missing}")
                    for name in expected:
                        (ts_dir / name).unlink(missing_ok=True)
                    if not same_dir:
                        _copy_atomic(stage_dir / "meta.json", checkpoint_dir / "meta.json")
                item["total_save_s"] = time.perf_counter() - t0
                logger.info(
                    f"[tpu_ckpt] step={step} async sync complete: blocking={blocking_s:.2f}s "
                    f"total={item['total_save_s']:.2f}s dir={checkpoint_dir}"
                )
        except Exception as exc:
            item["error"] = exc
            if save_state:
                try:
                    ts_dir.mkdir(parents=True, exist_ok=True)
                    (ts_dir / f".err_r{rank}").write_text(f"{type(exc).__name__}: {exc}\n")
                except OSError:
                    pass
        finally:
            if not same_dir:
                shutil.rmtree(stage_dir, ignore_errors=True)
                with _STAGE_LOCK:
                    _ACTIVE_STAGE_DIRS.discard(stage_dir)

    th = threading.Thread(target=_bg_worker, name=f"tpu_ckpt_s{step}_r{rank}", daemon=False)
    item["thread"] = th
    th.start()
    if not hasattr(trainer, "_tpu_async_saves"):
        trainer._tpu_async_saves = []
    trainer._tpu_async_saves.append(item)


def load_training_state_tpu(trainer, checkpoint_path, lbva_metrics, logger):
    """Bit-exact restore of FSDP2 sharded fp32 masters, fp32 AdamW state, LR scheduler, cursor, and RNG."""
    checkpoint_dir = Path(checkpoint_path)
    meta_path = checkpoint_dir / "meta.json"
    if not meta_path.exists():
        if trainer.config.rank == 0:
            logger.warning(f"Training state not found: {meta_path}, starting from step 0")
        return
    with open(meta_path) as f:
        meta = json.load(f)
    if not meta.get("has_training_state", True):
        if trainer.config.rank == 0:
            logger.warning(f"Weights-only checkpoint at {checkpoint_dir}, starting from step 0")
        return
    trainer.resumed_checkpoint_sha256 = lbva_metrics.checkpoint_sha256(checkpoint_dir)
    if trainer.config.rank == 0:
        logger.info(f"[tpu_ckpt] loading sharded training state from {checkpoint_dir} (sha={trainer.resumed_checkpoint_sha256})")

    rank = trainer.config.rank
    world_size = trainer.config.world_size
    if int(meta.get("world_size", -1)) != world_size:
        raise RuntimeError(
            f"TPU sharded resume requires matching world_size: checkpoint has {meta.get('world_size')}, current is {world_size}"
        )
    shard_path = checkpoint_dir / "training_state" / f"rank{rank}.pt"
    if not shard_path.exists():
        raise FileNotFoundError(f"missing TPU training state shard: {shard_path}")

    payload = torch.load(shard_path, map_location="cpu", weights_only=False)
    saved_model = payload["model"]
    saved_optim = payload["optim"]
    dev = trainer.device

    missing_params = []
    with torch.no_grad():
        for raw_name, p in trainer.transformer.named_parameters():
            name = strip_wrapper_prefixes(raw_name)
            if name not in saved_model:
                missing_params.append(name)
                continue
            t_loc = p.to_local() if hasattr(p, "to_local") else p
            t_loc.copy_(saved_model[name].to(device=dev, dtype=t_loc.dtype))

            if name in saved_optim:
                restored_st = {}
                for sk, entry in saved_optim[name].items():
                    if "value" in entry:
                        restored_st[sk] = entry["value"]
                    else:
                        ten = entry["tensor"]
                        if entry.get("is_dtensor"):
                            dt = torch.empty_like(p)
                            dt.to_local().copy_(ten.to(device=dev, dtype=dt.dtype))
                            restored_st[sk] = dt
                        elif entry.get("is_cpu"):
                            restored_st[sk] = ten.clone()
                        else:
                            restored_st[sk] = ten.to(device=dev)
                trainer.optimizer.state[p] = restored_st
    if missing_params:
        raise RuntimeError(f"TPU checkpoint {shard_path} missing {len(missing_params)} params: {missing_params[:5]}")

    trainer.lr_scheduler.load_state_dict(meta["lr_scheduler"])
    for pg, lr_val in zip(trainer.optimizer.param_groups, trainer.lr_scheduler.get_last_lr()):
        pg["lr"] = lr_val
    trainer.step = int(meta["step"])
    trainer.start_step = trainer.step

    rng_file = checkpoint_dir / "rng" / f"rank{rank}.pt"
    if rng_file.exists():
        rng = torch.load(rng_file, map_location="cpu", weights_only=False)
        if "cpu" in rng:
            torch.set_rng_state(rng["cpu"])
        if "tpu" in rng:
            _set_tpu_rng_state(rng["tpu"])

    trainer._build_loader(start_step=int(meta["data_cursor_step"]))
    synchronize()
    if dist.is_initialized():
        dist.barrier()
    if rank == 0:
        logger.info(f"[tpu_ckpt] restored step={trainer.step} with exact sharded fp32 model + AdamW state")
