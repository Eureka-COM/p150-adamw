#!/usr/bin/env bash
# Run from the WSL features tree. One simulator process at a time.
set -euo pipefail
here=$(cd "$(dirname "$0")";pwd)
features=$(dirname "$here")
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
log=$(mktemp -d "$features/logs/adamw14-XXXXXXXX")
echo "$log"
cd "$features/../generated/stability-146O631e"
run_cell() {
    nice -n 10 timeout 320 python3 tools/bh_dev.py run -t 1chip -- python -B -u "$here/mojo_update.py" "$@"
}
run_cell --sim 2>&1 | tee "$log/cells.log"
{
    run_cell --sequence
    run_cell --save "$log/state.bin"
    run_cell --resume "$log/state.bin"
} 2>&1 | tee "$log/sequence.log"
python3 -B "$here/audit_sequence.py" "$log/sequence.log"
