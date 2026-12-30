#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$root"
export K1_AUTO_ADAPTIVE=1
exec ./run.sh train --run ref22_feedback --reference-22 --feedback --continuous --workers 1 \
    --batches-per-block 50 --optimization-steps 80
