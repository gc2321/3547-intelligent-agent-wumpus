#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <comma-separated-limits> [additional runner args...]" >&2
  echo "Example: $0 1,2,3 --episodes 500 --quiet --risky-threshold 0.65" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LIMITS_RAW="$1"
shift

IFS=',' read -ra LIMITS <<< "$LIMITS_RAW"
if [[ ${#LIMITS[@]} -eq 0 ]]; then
  echo "No limits parsed from '$LIMITS_RAW'." >&2
  exit 1
fi

for limit in "${LIMITS[@]}"; do
  value="$(echo "$limit" | xargs)"
  if [[ -z "$value" ]]; then
    continue
  fi
  echo "=== risky_move_limit=$value ==="
  "$SCRIPT_DIR/run_wumpus.sh" --risky-move-limit "$value" "$@"
  echo
done
