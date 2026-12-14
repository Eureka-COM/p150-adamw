#!/usr/bin/env bash
# WSL replay. The original binary is also locked by hash in g3_update.py.
set -euo pipefail
here=$(cd "$(dirname "$0")";pwd)
features=$(dirname "$here")
export P150_REFS="$features/references/stage0-cpu-v1"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
log=$(mktemp -d "$features/logs/update15-XXXXXXXX")
echo "$log"
data=$(realpath "${1:-$features/logs/series15/first.bin}")
cd "$features/../generated/stability-146O631e"
nice -n 10 timeout 180 python3 tools/bh_dev.py run -t 1chip -- python -B -u "$here/g3_update.py" "$data" 2>&1 |tee "$log/update.log"
grep -E '^(VERIFIED|FIELD|PARAM|DONE)' "$log/update.log" |diff - "$here/series15.log"
