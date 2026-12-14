#!/usr/bin/env bash
# Run from the unpacked WSL feature tree. Requires the pinned step 1 archive.
set -euo pipefail
here=$(cd "$(dirname "$0")";pwd)
features=$(dirname "$here")
export P150_REFS="$features/references/stage0-cpu-v1"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
cd "$features/../generated/stability-146O631e"
previous="$features/logs/series19/records/1/g319-effect1-130159/result.safetensors"
test -f "$previous"
work=$(mktemp -d "$features/logs/live-XXXXXXXX")
echo "$work"
probe() {
    local dest=$1
    shift
    mkdir "$dest"
    local -a rc
    set +e
    nice -n 10 timeout 1200 python3 tools/bh_dev.py run -t 1chip --cwd "$dest" -- python -B -u "$@" 2>&1 | tee "$dest/raw.log"
    rc=("${PIPESTATUS[@]}")
    set -e
    echo "EXIT ${rc[0]} tee=${rc[1]}" | tee -a "$dest/raw.log"
    ((rc[0] == 0 && rc[1] == 0))
}
probe "$work/versions" "$features/p150-windows/versions.py" 1chip
for n in 2 3; do
    folder="$work/$n"
    probe "$folder" "$here/connected_step.py" "$previous" "$folder" "$n"
    grep -Fx "DONE CONNECTED $n" "$folder/raw.log"
    sha256sum "$folder"/*.safetensors > "$folder/SHA256SUMS"
    probe "$folder/replay" "$here/replay_loss.py" "$previous" "$folder/replay" "$n" "$folder/front.safetensors" "$folder/back.safetensors"
    grep -Fx "DEVICE LOSS $n" "$folder/replay/raw.log"
    sha256sum -c "$folder/SHA256SUMS"
    cmp "$folder/result.safetensors" "$folder/replay/result.safetensors"
    previous="$folder/result.safetensors"
done
