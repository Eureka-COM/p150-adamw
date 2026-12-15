#!/usr/bin/env bash
# Explicit launch only. No GPU access. Audit the archived states after TT exits.
set -euo pipefail
case "$#" in
    0) mode=refined ;;
    1) case "$1" in
        --integer-root) mode=integer ;;
        --integer-update) mode=integer-update ;;
        *) exit 2 ;;
       esac ;;
    *) exit 2 ;;
esac
here=$(cd "$(dirname "$0")";pwd)
features=$(dirname "$here")
input="$features/logs/g347-inputs/inputs.bin"
capture="$features/logs/g345-5090-222419"
py="$HOME/blackhole-p150/tt-metal/python_env/bin/python"
test -x "$py"
test -f "$input"
test -f "$capture/SHA256SUMS"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
cd "$features/../generated/stability-146O631e"
dest=$(mktemp -d "$features/logs/chain47-XXXXXXXX")
echo "$dest"
printf '%s\n' "$mode" > "$dest/root.txt"
sha256sum "$dest/root.txt" "$here"/{sqrt51,adam52}.{cpp,py} "$here"/{chain47,archive47,envelope47,order46}.py "$here/run_chain47.sh" "$features"/p150-kernels/{edge_refine,fp32_refine}.py "$input" > "$dest/code.sha256"
set +e
nice -n 12 timeout 7200 python3 tools/bh_dev.py run -t 1chip --cwd "$dest" -- python -B -u "$here/chain47.py" "$input" "$dest" "$@" 2>&1 | tee "$dest/raw.log"
rc=("${PIPESTATUS[@]}")
set -e
printf '%s\n' "${rc[0]}" > "$dest/exit.txt"
printf '%s\n' "${rc[1]}" > "$dest/tee.txt"
((rc[0]==0 && rc[1]==0))
sha256sum -c "$dest/code.sha256"
nice -n 12 "$py" -B -u "$here/archive47.py" audit "$capture" "$dest" 2>&1 | tee "$dest/audit.log"
