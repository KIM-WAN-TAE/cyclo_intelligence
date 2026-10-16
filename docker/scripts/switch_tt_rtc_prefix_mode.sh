#!/usr/bin/env bash

set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  switch_tt_rtc_prefix_mode.sh latency_adaptive
  switch_tt_rtc_prefix_mode.sh fixed_first_6
  switch_tt_rtc_prefix_mode.sh status

The selected mode is applied immediately by recreating only the GR00T
container. A plain `docker restart groot_server` keeps the selected mode.
Running `docker compose up` later without this script uses the default from
docker-compose.yml.
EOF
}

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
compose_file="${script_dir}/../docker-compose.yml"
container_name="groot_server"

read_applied_mode() {
  docker inspect --format '{{range .Config.Env}}{{println .}}{{end}}' "${container_name}" \
    | sed -n 's/^CYCLO_TT_RTC_PREFIX_MODE=//p'
}

requested_mode="${1:-}"
if [[ "${requested_mode}" == "status" ]]; then
  applied_mode="$(read_applied_mode)"
  if [[ -z "${applied_mode}" ]]; then
    echo "CYCLO_TT_RTC_PREFIX_MODE is not set in ${container_name}." >&2
    exit 1
  fi
  echo "${applied_mode}"
  exit 0
fi

case "${requested_mode}" in
  latency_adaptive|fixed_first_6)
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac

echo "Applying CYCLO_TT_RTC_PREFIX_MODE=${requested_mode} to ${container_name}..."
CYCLO_TT_RTC_PREFIX_MODE="${requested_mode}" \
  docker compose -f "${compose_file}" up -d --force-recreate groot

applied_mode="$(read_applied_mode)"
if [[ "${applied_mode}" != "${requested_mode}" ]]; then
  echo "Mode verification failed: expected ${requested_mode}, got ${applied_mode:-unset}." >&2
  exit 1
fi

docker ps --filter "name=^/${container_name}$" \
  --format '{{.Names}}\t{{.Status}}\t{{.Image}}'
echo "Applied mode: ${applied_mode}"
