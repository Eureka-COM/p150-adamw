#!/usr/bin/env bash
# WSL only. Run two independent processes and compare every record.
set -euo pipefail
here=$(cd "$(dirname "$0")";pwd)
features=$(dirname "$here")
export P150_REFS="$features/references/stage0-cpu-v1"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
log=$(mktemp -d "$features/logs/update16-XXXXXXXX")
echo "$log"
cd "$features/../generated/stability-146O631e"
for action in checkpoint resume;do
  nice -n 10 timeout 660 python3 tools/bh_dev.py run -t 1chip -- python -B -u "$here/two_steps.py" --steps 100 "--$action" "$log/step50.safetensors" 2>&1 | tee "$log/$action.raw"
  grep -E '^(BEGIN |PARAM |FIELD |MATCH |SAVED |RELOADED |DONE )' "$log/$action.raw" > "$log/$action.log"
done
nice -n 10 timeout 60 python3 tools/bh_dev.py run -t 1chip -- python -B "$here/audit_steps.py" "$log/checkpoint.log" "$log/resume.log"
grep -hE '^(MATCH |SAVED |RELOADED |DONE )' "$log/checkpoint.log" "$log/resume.log" |diff - "$here/series16.log"
