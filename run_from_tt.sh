#!/usr/bin/env bash
# WSL, fresh first steps on two inputs. Do not reuse externally supplied checkpoints.
set -euo pipefail
here=$(cd "$(dirname "$0")";pwd)
features=$(dirname "$here")
export P150_REFS="$features/references/stage0-cpu-v1"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
mkdir -p "$features/logs"
log=$(mktemp -d "$features/logs/from-tt-XXXXXXXX")
echo "$log"
pt="$features/p150-pytorch"
cd "$features/../generated/stability-146O631e"
probe() {
    local name=$1
    shift
    local -a rc
    set +e
    nice -n 10 timeout 1200 python3 tools/bh_dev.py run -t 1chip --cwd "$folder" -- python -B -u "$@" 2>&1 |tee "$folder/$name.raw"
    rc=("${PIPESTATUS[@]}")
    set -e
    echo "EXIT ${rc[0]} tee=${rc[1]}" |tee -a "$folder/$name.raw"
    ((rc[0] == 0 && rc[1] == 0))
}
for n in 1 2; do
    folder="$log/$n"
    mkdir "$folder"
    probe versions "$features/p150-windows/versions.py" 1chip
    probe front "$pt/save_core.py" "$n" "$folder/core.safetensors"
    sha256sum "$folder/core.safetensors" > "$folder/SHA256SUMS"
    probe back "$pt/continue_core.py" "$n" "$folder" --core "$folder/core.safetensors"
    sha256sum "$folder"/{mid,back}.safetensors >> "$folder/SHA256SUMS"
    sha256sum -c "$folder/SHA256SUMS"
    probe step "$here/step_from_tt.py" "$n" "$folder/core.safetensors" "$folder/back.safetensors"
    sha256sum -c "$folder/SHA256SUMS"
    grep -Fx "DONE STEP $n" "$folder/step.raw"
    probe effect "$here/root_effect.py" "$n" "$folder/core.safetensors" "$folder/back.safetensors" "$folder/result.safetensors"
    sha256sum -c "$folder/SHA256SUMS"
    grep -Fx "ARCHIVE $n $(sha256sum "$folder/result.safetensors" |cut -d' ' -f1)" "$folder/effect.raw"
    for name in step effect; do
        for file in core back; do
            grep -Fx "SOURCE $file.safetensors $(sha256sum "$folder/$file.safetensors" |cut -d' ' -f1)" "$folder/$name.raw"
        done
        sed -n '/^DCORE /,/^DONE STEP /p' "$folder/$name.raw" |grep -E '^(DCORE |EXACT |GRADIENT |CONTROL |PARAM |FIELD |STATE |DONE STEP )' > "$folder/$name.out"
    done
    diff -u "$folder/step.out" "$folder/effect.out"
    grep -E '^(DCORE |EXACT |GRADIENT |CONTROL |PARAM |FIELD |STATE |DONE STEP )' "$folder/step.raw" >> "$log/step19.log"
done
diff -u "$here/step19.log" "$log/step19.log"
