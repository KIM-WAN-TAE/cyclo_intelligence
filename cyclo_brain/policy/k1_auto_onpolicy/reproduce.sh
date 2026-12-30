#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export K1_BC_REPLAY_RUN="${1:-bc_reproduction}"
[[ $# -le 2 && ( $# -lt 2 || "$2" == --training-only ) && "$K1_BC_REPLAY_RUN" =~ ^bc_reproduction[A-Za-z0-9_]*$ ]] || exit 2
if [[ $# -gt 0 ]]; then shift; fi
out="$PWD/runs/$K1_BC_REPLAY_RUN"
mkdir -p "$out"
exec 9>"$out/pipeline.lock"
flock -n 9
source "$PWD/k1_env.sh"
if [[ ! -f "$out/lineage.json" ]]; then
    "$k1_python" -S -m k1_auto.lineage
fi
while ! flock -n "$out/replay.lock" true; do
    [[ ! -e "$out/STOP" ]] || exit 0
    sleep 20
done
if [[ ! -f "$out/run_00110/verified.json" ]]; then
    nice -n 12 "$k1_python" -S -u -m k1_auto.axis_replay --through 110
fi
[[ ! -e "$out/STOP" ]] || exit 0
exec nice -n 12 "$k1_python" -S -u -m k1_auto.focus_replay "$@"
