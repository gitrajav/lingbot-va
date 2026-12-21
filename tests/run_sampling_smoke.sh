#!/usr/bin/env bash
# Run the packed trainer on two CPU ranks and two microbatches per step.
set -euo pipefail
cd "$(dirname "$0")/.."
py=${1:-python3}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export LBVA_DEVICE=cpu OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0
"$py" tests/cpu_smoke.py --phase make --work "$work"
for mode in upstream_random det_v1 fixed; do
  schedule=$mode
  window=None
  if [[ $mode == fixed ]]; then schedule=det_v1; window=64; fi
  "$py" -m torch.distributed.run --standalone --nproc_per_node 2 tests/cpu_smoke.py \
    --phase train --work "$work" --config-name robotwin_harness \
    --set wan22_pretrained_model_name_or_path="$work/base" --set pack_root="$work/pack" \
    --set load_worker=0 --set num_steps=6 --set gradient_accumulation_steps=2 \
    --set save_interval=100 --set gc_interval=1000 --set chunk_window_schedule="$schedule" \
    --set force_window_size="$window" --save-root "$work/$mode"
done
"$py" - "$work" <<'PY'
import json
from pathlib import Path
import sys

sys.path.insert(0, 'wan_va')
from utils.det import det_v1_schedule

for mode in ('upstream_random', 'det_v1', 'fixed'):
    path = Path(sys.argv[1]) / mode / 'metrics/train_metrics.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    steps = [r for r in rows if r['record'] == 'train_step']
    assert len(steps) == 6 and all(not r['nonfinite'] for r in steps)
    if mode == 'upstream_random':
        draws = [r['chunk_window_by_micro_rank'] for r in steps]
        assert all(len(s) == 2 and all(len(g) == 2 for g in s) for s in draws)
        assert all(1 <= c <= 4 and 4 <= w <= 64 for s in draws for g in s for c, w in g)
        assert any(g[0] != g[1] for s in draws for g in s)
        assert all(any(s[0][r] != s[1][r] for s in draws) for r in (0, 1))
        print('First step [microbatch][rank]:', draws[0])
    else:
        window = 64 if mode == 'fixed' else None
        for row in steps:
            assert (row['chunk_size'], row['window_size']) == det_v1_schedule(0, row['step'], window)
    print(mode, 'PASS')
PY
