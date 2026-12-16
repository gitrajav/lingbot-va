# Keyed, device-independent randomness for reproducible training inputs.
#
# Every random draw that shapes a training or eval sample comes from a CPU torch.Generator
# whose seed is derived from a string key, so the same (seed, step, position) produces
# bit-identical noise, timestep ids, coin flips and (chunk_size, window_size) on any device,
# world size, or after a resume. Tensors are generated on CPU and moved to the device after.
import hashlib
import json

import torch

CHUNK_SIZE_RANGE = (1, 5)    # upstream torch.randint(1, 5): chunk_size in 1..4
WINDOW_SIZE_RANGE = (4, 65)  # upstream torch.randint(4, 65): window_size in 4..64


def key_to_seed(*parts):
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def keyed_generator(*parts):
    g = torch.Generator(device="cpu")
    g.manual_seed(key_to_seed(*parts))
    return g


def train_sample_generator(seed, step, position):
    """Generator for the micro batch at global `position` of optimizer step `step`."""
    return keyed_generator("lbva", seed, step, position)


def eval_sample_generator(eval_seed, row_id):
    return keyed_generator("lbva-eval", eval_seed, row_id)


def _draw_chunk_window(g, force_window_size):
    chunk_size = int(torch.randint(*CHUNK_SIZE_RANGE, (1,), generator=g).item())
    window_size = int(torch.randint(*WINDOW_SIZE_RANGE, (1,), generator=g).item())
    if force_window_size is not None:
        window_size = int(force_window_size)
    return chunk_size, window_size


def det_v1_schedule(seed, step, force_window_size=None):
    """(chunk_size, window_size) for an optimizer step, shared by all micro batches of the step.

    Same marginal distribution as upstream (uniform chunk 1..4, window 4..64) but keyed by
    (seed, step); force_window_size pins the window (64 in long-clip cells)."""
    return _draw_chunk_window(keyed_generator("lbva-sched", seed, step), force_window_size)


def det_v1_eval_schedule(eval_seed, row_id, force_window_size=None):
    return _draw_chunk_window(keyed_generator("lbva-eval-sched", eval_seed, row_id),
                              force_window_size)


def sample_timestep_id_keyed(batch_size, generator, min_timestep_bd=0.0, max_timestep_bd=1.0,
                             num_train_timesteps=1000):
    """utils.sample_timestep_id with an explicit generator (same arithmetic)."""
    u = torch.rand(size=[batch_size], generator=generator)
    u = u * (max_timestep_bd - min_timestep_bd) + min_timestep_bd
    return (u * num_train_timesteps).clamp(min=0, max=num_train_timesteps - 1).to(torch.int64)


class StepSampler(torch.utils.data.Sampler):
    """Deterministic, resumable sample order for one rank.

    The global order is the concatenation of per-epoch permutations of range(n) keyed by
    (seed, epoch). Optimizer step s consumes global positions [s*G, (s+1)*G) with
    G = world_size * batch_size * grad_accum; position p goes to micro batch
    p // (world_size * batch_size) and rank (p // batch_size) % world_size. The order is
    therefore independent of the world size for a fixed G. `start` is a global cursor."""

    def __init__(self, n, seed, rank, world_size, batch_size=1, start=0, shuffle=True):
        self.n = n
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.batch_size = batch_size
        self.start = start
        self.shuffle = shuffle
        self._perms = {}

    def global_index(self, pos):
        epoch, off = divmod(pos, self.n)
        if not self.shuffle:
            return off
        if epoch not in self._perms:
            self._perms = {epoch: torch.randperm(
                self.n, generator=keyed_generator("lbva-order", self.seed, epoch)).tolist()}
        return self._perms[epoch][off]

    def __iter__(self):
        span = self.world_size * self.batch_size
        # First position of this rank's slot in the span that contains `start`.
        base = (self.start // span) * span + self.rank * self.batch_size
        while True:
            for i in range(self.batch_size):
                yield self.global_index(base + i)
            base += span

    def __len__(self):
        # Infinite stream; the trainer stops by step count.
        return 2**62


class StreamSampler(torch.utils.data.Sampler):
    """Sample order read from a frozen stream file (e.g. PARITY_STREAM.jsonl).

    Each line is {"seed", "step", "bucket", "row_ids": [...]}; row_ids are manifest row ids.
    Micro batch m of step s on rank r reads columns
    m*world_size*batch_size + r*batch_size + i, i < batch_size, the same column order as the
    keyed noise positions, so both arms consume identical rows and noise for any world size."""

    def __init__(self, stream_file, row_id_to_index, seed, rank, world_size, batch_size=1,
                 grad_accum=1, start_step=0):
        self.steps = {}
        with open(stream_file) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if "seed" in rec and rec["seed"] != seed:
                    continue
                if rec["step"] in self.steps:
                    raise ValueError(f"duplicate step {rec['step']} for seed {seed} in {stream_file}")
                self.steps[rec["step"]] = rec
        if not self.steps:
            raise ValueError(f"no stream entries for seed {seed} in {stream_file}")
        self.row_id_to_index = row_id_to_index
        self.rank = rank
        self.world_size = world_size
        self.batch_size = batch_size
        self.grad_accum = grad_accum
        self.start_step = start_step
        need = world_size * batch_size * grad_accum
        for s, rec in self.steps.items():
            if len(rec["row_ids"]) < need:
                raise ValueError(f"stream step {s} has {len(rec['row_ids'])} row_ids < {need}")

    def __iter__(self):
        step = self.start_step
        while step in self.steps:
            row_ids = self.steps[step]["row_ids"]
            for m in range(self.grad_accum):
                for i in range(self.batch_size):
                    col = (m * self.world_size + self.rank) * self.batch_size + i
                    yield self.row_id_to_index[row_ids[col]]
            step += 1

    def __len__(self):
        # Count contiguous steps available starting from start_step.
        n = 0
        s = self.start_step
        while s in self.steps:
            n += 1
            s += 1
        return n * self.grad_accum * self.batch_size


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Print the det_v1 (chunk_size, window_size) table")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--force-window-size", type=int, default=None)
    a = ap.parse_args()
    print("step,chunk_size,window_size")
    for s in range(a.steps):
        print(s, *det_v1_schedule(a.seed, s, a.force_window_size), sep=",")
