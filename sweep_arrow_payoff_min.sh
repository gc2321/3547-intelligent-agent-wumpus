#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <comma-separated-minimums> [additional runner args...]" >&2
  echo "Example: $0 1,2,3 --episodes 400 --quiet" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VALUES_RAW="$1"
shift

IFS=',' read -ra MINIMUMS <<< "$VALUES_RAW"
if [[ ${#MINIMUMS[@]} -eq 0 ]]; then
  echo "No arrow_frontier_payoff_min values parsed from '$VALUES_RAW'." >&2
  exit 1
fi

append_risk_flag=1
for arg in "$@"; do
  if [[ "$arg" == "--risk-threshold" || "$arg" == --risk-threshold=* ]]; then
    append_risk_flag=0
    break
  fi
done

for minimum in "${MINIMUMS[@]}"; do
  value="$(echo "$minimum" | xargs)"
  if [[ -z "$value" ]]; then
    continue
  fi
  echo "=== arrow_frontier_payoff_min=$value ==="
  if [[ $append_risk_flag -eq 1 ]]; then
    "$SCRIPT_DIR/run_wumpus.sh" --arrow-frontier-payoff-min "$value" --risk-threshold 0.5 "$@"
  else
    "$SCRIPT_DIR/run_wumpus.sh" --arrow-frontier-payoff-min "$value" "$@"
  fi
  echo
done
