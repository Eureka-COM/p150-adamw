#!/usr/bin/env bash
# Run from the stability project directory. Keep the raw stream and a runner receipt.
set -euo pipefail
here=$(cd "$(dirname "$0")";pwd)
log=$1
for action in checkpoint resume;do
    nonce=$(python3 -c 'import secrets;print(secrets.token_hex(16))')
    raw="$log/$action.raw"
    code=$(sha256sum "$here/two_steps.py" |cut -d' ' -f1)
    rc=0
    G3_AUDIT_NONCE="$nonce" nice -n 10 timeout 660 python3 tools/bh_dev.py run -t 1chip -- python -B -u "$here/two_steps.py" --steps 100 "--$action" "$log/step50.safetensors" >"$raw" 2>&1 || rc=$?
    printf '%s %s %s %s %s\n' "$action" "$nonce" "$code" "$rc" "$(sha256sum "$raw"|cut -d' ' -f1)" >>"$log/runner.log"
    if (( rc ));then tail -15 "$raw";exit "$rc";fi
    sha256sum "$log/step50.safetensors" |cut -d' ' -f1 >>"$log/runner.log"
    tail -1 "$raw"
done
