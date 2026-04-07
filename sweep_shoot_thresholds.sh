#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <comma-separated-thresholds> [additional runner args...]" >&2
  echo "Example: $0 0.6,0.65,0.7 --episodes 500 --quiet" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
THRESHOLDS_RAW="$1"
shift

IFS=',' read -ra THRESHOLDS <<< "$THRESHOLDS_RAW"
if [[ ${#THRESHOLDS[@]} -eq 0 ]]; then
  echo "No shoot thresholds parsed from '$THRESHOLDS_RAW'." >&2
  exit 1
fi

append_risk_flag=1
for arg in "$@"; do
  if [[ "$arg" == "--risk-threshold" || "$arg" == --risk-threshold=* ]]; then
    append_risk_flag=0
    break
  fi
done

for threshold in "${THRESHOLDS[@]}"; do
  value="$(echo "$threshold" | xargs)"
  if [[ -z "$value" ]]; then
    continue
  fi
  echo "=== shoot_threshold=$value ==="
  if [[ $append_risk_flag -eq 1 ]]; then
    "$SCRIPT_DIR/run_wumpus.sh" --shoot-threshold "$value" --risk-threshold 0.5 "$@"
  else
    "$SCRIPT_DIR/run_wumpus.sh" --shoot-threshold "$value" "$@"
  fi
  echo
done
