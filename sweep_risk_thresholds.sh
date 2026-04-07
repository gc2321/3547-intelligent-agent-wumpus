#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <comma-separated-thresholds> [additional runner args...]" >&2
  echo "Example: $0 0.4,0.5,0.6 --episodes 500 --quiet" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
THRESHOLDS_RAW="$1"
shift

IFS=',' read -ra THRESHOLDS <<< "$THRESHOLDS_RAW"
if [[ ${#THRESHOLDS[@]} -eq 0 ]]; then
  echo "No risk thresholds parsed from '$THRESHOLDS_RAW'." >&2
  exit 1
fi

for threshold in "${THRESHOLDS[@]}"; do
  value="$(echo "$threshold" | xargs)"
  if [[ -z "$value" ]]; then
    continue
  fi
  echo "=== risk_threshold=$value ==="
  "$SCRIPT_DIR/run_wumpus.sh" --risk-threshold "$value" "$@"
  echo
done
