#!/usr/bin/env bash
# Reuse a named run, or create a disjoint run from the verified BC and 48 demonstrations.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$root"
if [[ "${1:-}" == "--from-bc" ]]; then
    shift
    exec ./reproduce.sh "$@"
fi
mode=()
if [[ "${1:-}" == "--rule-based" ]]; then
    shift
    mode=(--rule-based)
    run_name="${1:-bc_rules}"
else
    run_name="${1:-bc_feedback}"
fi
if [[ ! "$run_name" =~ ^[A-Za-z0-9_-]+$ || $# -gt 1 ]]; then
    echo "Usage: ./feedback.sh [--rule-based] [run_name] | ./feedback.sh --from-bc [bc_reproduction_NAME [--training-only]]" >&2
    exit 2
fi
folder="$root/runs/$run_name"
mkdir -p "$folder"
if [[ -e "$folder/STOP" ]]; then
    echo "STOP requested for $run_name" >&2
    exit 0
fi
export K1_AUTO_ADAPTIVE=1
if [[ "$run_name" == "bc_feedback" ]]; then
    export K1_PILOT_LOCK="$folder/interventions/seat_v1/pilot.lock"
    export K1_DESCENT_LOCK="$folder/interventions/descent_95/slot.lock"
    export K1_REFERENCE_LOCK="$root/runs/ref22_feedback/worker.lock"
    mkdir -p "$folder/interventions/seat_v1" "$folder/interventions/descent_95" "$root/runs/ref22_feedback"
fi
exec ./run.sh train --run "$run_name" --feedback "${mode[@]}" --continuous \
    --batches-per-block 50 --optimization-steps 80 --workers 2
