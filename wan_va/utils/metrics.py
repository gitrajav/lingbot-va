# Per-step JSONL metrics (schema v1) and compile statistics for the harness.
import datetime
import hashlib
import json
import os
import subprocess
import uuid

import torch

SCHEMA_VERSION = 1


def new_run_id():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]


def git_info(path):
    def run(*args):
        try:
            return subprocess.check_output(["git", "-C", path, *args], text=True,
                                           stderr=subprocess.DEVNULL, timeout=10).strip()
        except (OSError, subprocess.SubprocessError):
            return None
    sha = os.environ.get("LBVA_GIT_SHA") or run("rev-parse", "HEAD")
    dirty = os.environ.get("LBVA_GIT_DIRTY")
    if dirty is not None:
        dirty = dirty.strip().lower() not in ("0", "false", "")
    else:
        status = run("status", "--porcelain", "--untracked-files=no")
        dirty = None if status is None else bool(status)
    return sha, dirty


def checkpoint_sha256(checkpoint_dir):
    """Deterministic SHA256 digest of a saved training checkpoint's metadata."""
    h = hashlib.sha256()
    found = False
    for rel in ("meta.json", os.path.join("training_state", ".metadata")):
        p = os.path.join(str(checkpoint_dir), rel)
        if os.path.isfile(p):
            with open(p, "rb") as f:
                h.update(rel.encode("utf-8") + b"\0" + f.read())
            found = True
    return h.hexdigest() if found else None


def dtype_name(dtype):
    return str(dtype).replace("torch.", "")


def dtype_histogram(tensors):
    hist = {}
    for t in tensors:
        name = dtype_name(t.dtype)
        hist[name] = hist.get(name, 0) + 1
    return hist


def is_fp8(dtype):
    return "float8" in str(dtype)


def _is_tpu_device():
    try:
        from distributed.device import device_type
        return device_type() == "tpu"
    except ImportError:
        acc = torch.accelerator.current_accelerator()
        return acc is not None and acc.type == "tpu"


def compile_stats():
    """(recompiles, graph_breaks) from torch._dynamo bookkeeping, or (None, None)."""
    try:
        from torch._dynamo.utils import counters, get_compilation_metrics
    except ImportError:
        return None, None
    graph_breaks = int(sum(counters["graph_break"].values()))
    if _is_tpu_device():
        seen = set()
        for m in get_compilation_metrics():
            cid = str(m.compile_id or "")
            parts = cid.split("/")
            if len(parts) >= 2:
                attempt = parts[1].split("_")[0]
                if attempt.isdigit() and int(attempt) > 0:
                    seen.add(cid)
        return len(seen), graph_breaks
    else:
        recompiles = 0
        for m in get_compilation_metrics():
            cid = str(m.compile_id or "")
            # compile_id "frame/attempt[_restart]": attempt > 0 means a recompile of that frame.
            parts = cid.split("/")
            if len(parts) >= 2:
                attempt = parts[1].split("_")[0]
                if attempt.isdigit() and int(attempt) > 0:
                    recompiles += 1
        return recompiles, graph_breaks


def raise_compile_metrics_limit(limit=100000):
    try:
        from torch._dynamo.utils import set_compilation_metrics_limit
        set_compilation_metrics_limit(limit)
    except ImportError:
        pass


class JsonlWriter:
    """Rank 0 appends one JSON object per line and flushes immediately."""

    def __init__(self, path, enabled):
        self.enabled = enabled
        self.path = path
        if enabled:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            self._f = open(path, "a", buffering=1)

    def write(self, record):
        if self.enabled:
            self._f.write(json.dumps(record, sort_keys=False) + "\n")
            self._f.flush()

    def close(self):
        if self.enabled:
            self._f.close()


def to_float(x):
    if x is None:
        return None
    if hasattr(x, "full_tensor"):
        x = x.full_tensor()
    if torch.is_tensor(x):
        x = x.detach().float().cpu().item()
    return float(x)
