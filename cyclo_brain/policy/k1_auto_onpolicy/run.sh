#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/k1_env.sh"
if [[ "${1:-}" == test ]]; then
    shift
    exec nice -n 8 "$k1_python" -S -m unittest discover -s "$app_root/tests" "$@"
fi
exec nice -n 8 "$k1_python" -S -m k1_auto "$@"
