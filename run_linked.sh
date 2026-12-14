#!/usr/bin/env bash
# Sequential WSL ttsim steps. A new output directory is mandatory.
set -euo pipefail
here=$(cd "$(dirname "$0")";pwd)
base=${P150_FEATURES:-$(dirname "$here")}
previous=$(realpath -e "$1")
work=$(realpath -m "$2")
start=$3
end=$4
[[ $start =~ ^[1-9][0-9]{0,2}$ && $end =~ ^[1-9][0-9]{0,2}$ ]]
(( start>=3 && start<=end && end<=100 ))
mkdir "$work"
export P150_REFS="$base/references/stage0-cpu-v1"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
ulimit -c 0
cd "$base/../generated/stability-146O631e"
log="$work/progress.log"
event(){
    echo "$(date -u +%FT%TZ) $*" |tee -a "$log"
}
trap 'rc=$?;event "EXIT $rc"' EXIT
# Halt between jobs, never in the middle of a successfully progressing step.
deadline=$((SECONDS+21600))
trap 'exit 143' TERM HUP INT
event "START $start $end"
sha256sum "$previous" > "$work/initial.sha256"
sha256sum "$here"/*.py "$here"/../p150-pytorch/*.py "$here"/../p150-kernels/*.py > "$work/code.sha256"
nice -n 10 timeout 90 python3 tools/bh_dev.py run -t 1chip --cwd "$work" -- python -B -u "$base/p150-windows/versions.py" 1chip |& tee "$work/versions.log"
for ((n=start;n<=end;n++));do
    if ((SECONDS>=deadline));then event "PAUSED BEFORE $n";exit 0;fi
    dir="$work/step$n"
    mkdir "$dir"
    sha256sum -c --quiet "$work/code.sha256"
    before=$(sha256sum "$previous" |cut -d' ' -f1)
    event "BEGIN $n $before"
    raw="$dir/raw.log"
    nice -n 10 timeout 2400 python3 tools/bh_dev.py run -t 1chip --cwd "$dir" -- python -B -u "$here/linked_step.py" "$previous" "$dir" "$n" > "$raw" 2>&1 &
    pid=$!
    last=-1
    unchanged=0
    while kill -0 "$pid" 2>/dev/null;do
        size=$(stat -c%s "$raw" 2>/dev/null||echo 0)
        if [[ "$size" == "$last" ]];then
            unchanged=$((unchanged+1))
            if ((unchanged==2));then event "POSSIBLE STALL $n $size";fi
        else
            unchanged=0
            event "TRACE $n $size $(tail -n1 "$raw" 2>/dev/null|cut -c1-105)"
        fi
        last=$size
        sleep 45
    done
    rc=0
    wait "$pid" || rc=$?
    echo "EXIT $rc" >> "$raw"
    if ((rc));then event "FAILED $n $rc";exit "$rc";fi
    grep -Fx "DONE LINKED $n" "$raw"
    grep -Fx "SOURCE result.safetensors $before" "$raw"
    grep -Fx "FILE result.safetensors $(sha256sum "$dir/result.safetensors"|cut -d' ' -f1)" "$raw"
    grep -Fx "$(grep '^MATCH ' "$here/series16.log"|sed -n "${n}p")" "$raw"
    if grep -q 'Traceback (most recent call last)' "$raw";then exit 1;fi
    sha256sum "$dir"/*.safetensors "$raw" > "$dir/SHA256SUMS"
    sha256sum -c --quiet "$dir/SHA256SUMS"
    previous="$dir/result.safetensors"
    event "COMPLETE $n $(grep "^STATE $n " "$raw")"
done
event "DONE $end"
