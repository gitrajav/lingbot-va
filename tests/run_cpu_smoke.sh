#!/usr/bin/env bash
# CPU smoke test: 2 gloo ranks, tiny 2-layer model. Usage: bash tests/run_cpu_smoke.sh [python]
set -euo pipefail
PY=${1:-python3}
REPO=$(cd "$(dirname "$0")/.." && pwd)
WORK=$(mktemp -d /tmp/lbva_cpu_smoke.XXXXXX)
export LBVA_DEVICE=cpu OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0
TR="$(dirname "$PY")/torchrun"
[ -x "$TR" ] || TR="$PY -m torch.distributed.run"
COMMON=(--config-name robotwin_harness
  --set wan22_pretrained_model_name_or_path="$WORK/base"
  --set pack_root="$WORK/pack" --set load_worker=0
  --set num_steps=6 --set save_interval=3 --set eval_interval=6 --set gc_interval=1000)
run() { systemd-run --user --scope -q -p MemoryMax=8G $TR --nproc_per_node 2 --master_port "$1" \
  "$REPO/tests/cpu_smoke.py" --phase train --work "$WORK" "${@:2}"; }
cd "$REPO"
"$PY" tests/cpu_smoke.py --phase make --work "$WORK"
run 29611 "${COMMON[@]}" --save-root "$WORK/runA"  > "$WORK/runA.log" 2>&1
run 29612 "${COMMON[@]}" --save-root "$WORK/runA2" > "$WORK/runA2.log" 2>&1
run 29613 "${COMMON[@]}" --save-root "$WORK/runB" \
  --set resume_from="$WORK/runA/checkpoints/checkpoint_step_3" > "$WORK/runB.log" 2>&1
"$PY" tests/cpu_smoke.py --phase check --work "$WORK"
echo "work dir: $WORK"
