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
bash "$here/record_chain.sh" "$log"
nice -n 10 timeout 60 python3 tools/bh_dev.py run -t 1chip -- python -B "$here/audit_steps.py" "$log"
