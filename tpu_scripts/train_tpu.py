#!/usr/bin/env python3
"""Single-host (2x2x1, 8 TCs) and multi-host (2x4x4, 8 hosts x 8 TCs = 64 TCs) TPU launcher for wan_va/train.py.

Usage (from the repo root, inside a pod):
  python tpu_scripts/train_tpu.py [--nproc 8] -- --config-name robotwin_harness --set attn_mode=tpu_df ...

torch_tpu binds each process to its own TensorCore from RANK / LOCAL_RANK / WORLD_SIZE at import
time, so the parent never imports torch_tpu, and every worker sets them before importing it.
Single-host uses a FileStore on /dev/shm; multi-host resolves worker 0's IPv6 headless JobSet DNS
for MASTER_ADDR (IPv6-only TPU pods) and builds TORCH_TPU_SLICEBUILDER_ADDRESSES across all hosts.
"""
import argparse
import os
import socket
import sys
import time

TOPOLOGY = {
    "2x2x1": "2,2,1,2",  # 4th dim: 2 TensorCores per chip -> 8 ranks
    "2x4x4": "2,4,4,2",  # 32 chips x 2 TCs/chip -> 64 ranks (8 hosts x 8 TCs)
}


def _resolve_ipv6(host: str, port: int, timeout_s: float = 180.0) -> str:
    """Wait for JobSet headless DNS to return an IPv6 address (for IPv6-only TPU pods)."""
    deadline = time.time() + timeout_s
    last_err = None
    while time.time() < deadline:
        try:
            infos = socket.getaddrinfo(host, port, socket.AF_INET6, socket.SOCK_STREAM)
            if infos:
                return infos[0][4][0]
        except OSError as e:
            last_err = e
        time.sleep(1.0)
    raise TimeoutError(f"IPv6 DNS resolution failed for {host}:{port} after {timeout_s}s: {last_err}")


def _worker(local_rank, node_rank, nproc, nnodes, train_argv):
    rank = node_rank * nproc + local_rank
    world = nnodes * nproc
    os.environ.update(
        RANK=str(rank),
        LOCAL_RANK=str(local_rank),
        WORLD_SIZE=str(world),
        NODE_RANK=str(node_rank),
        NNODES=str(nnodes),
        TORCH_TPU_DEVICES_PER_HOST=str(nproc),
        LBVA_DEVICE="tpu",
        LBVA_DIST_BACKEND="tpu_dist",
    )
    import torch_tpu  # noqa: F401
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(repo, "wan_va"))
    os.chdir(os.path.join(repo, "wan_va"))
    sys.argv = ["train.py"] + list(train_argv)
    import train  # noqa: E402
    from utils import init_logger  # noqa: E402
    init_logger()
    train.main()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nproc", type=int, default=8)
    ap.add_argument("train_argv", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    argv = a.train_argv[1:] if a.train_argv[:1] == ["--"] else a.train_argv

    topo_name = os.environ.get("LBVA_TOPOLOGY", "2x2x1")
    hostnames_env = os.environ.get("TPU_WORKER_HOSTNAMES", "")
    hosts = [h.strip() for h in hostnames_env.split(",") if h.strip()]
    nnodes = int(os.environ.get("LBVA_NNODES", str(max(len(hosts), 1))))
    os.environ.setdefault("TORCH_TPU_DEVICES_PER_HOST", str(a.nproc))
    os.environ.setdefault("TORCH_TPU_TOPOLOGY", TOPOLOGY[topo_name])

    if nnodes == 1:
        node_rank = 0
        os.environ.pop("JOB_COMPLETION_INDEX", None)
        os.environ["LBVA_FILE_STORE"] = f"/dev/shm/lbva_store_{os.getpid()}"
        os.environ["MASTER_ADDR"] = "::1"
        os.environ.setdefault("MASTER_PORT", "29511")
        os.environ.setdefault(
            "TORCH_TPU_SLICEBUILDER_ADDRESSES",
            ",".join(f"localhost:{29600 + i}" for i in range(a.nproc)),
        )
    else:
        node_rank = int(
            os.environ.get("NODE_RANK")
            or os.environ.get("TPU_WORKER_ID")
            or os.environ.get("JOB_COMPLETION_INDEX")
            or "0"
        )
        if len(hosts) != nnodes:
            job = os.environ.get("LBVA_JOB_NAME") or os.environ.get("JOB")
            if not job:
                raise SystemExit(f"multi-host nnodes={nnodes} requires TPU_WORKER_HOSTNAMES or LBVA_JOB_NAME")
            hosts = [f"{job}-w-0-{i}.{job}" for i in range(nnodes)]
            os.environ["TPU_WORKER_HOSTNAMES"] = ",".join(hosts)
        master_port = int(os.environ.get("MASTER_PORT", "29511"))
        # Wait for all hosts' IPv6 DNS records before starting distributed rendezvous.
        resolved = [_resolve_ipv6(h, master_port) for h in hosts]
        os.environ.pop("LBVA_FILE_STORE", None)
        os.environ["MASTER_ADDR"] = resolved[0]
        os.environ["MASTER_PORT"] = str(master_port)
        os.environ["NNODES"] = str(nnodes)
        os.environ["NODE_RANK"] = str(node_rank)
        base_sb_port = int(os.environ.get("TORCH_TPU_BASE_PORT", "29600"))
        os.environ.setdefault(
            "TORCH_TPU_SLICEBUILDER_ADDRESSES",
            ",".join(f"{h}:{base_sb_port + i}" for h in hosts for i in range(a.nproc)),
        )
        print(
            f"[train_tpu] multi-host topo={topo_name} nnodes={nnodes} node_rank={node_rank} "
            f"master=[{resolved[0]}]:{master_port} world={nnodes * a.nproc}",
            flush=True,
        )

    import torch.multiprocessing as mp
    mp.spawn(_worker, args=(node_rank, a.nproc, nnodes, argv), nprocs=a.nproc, join=True)


if __name__ == "__main__":
    main()
