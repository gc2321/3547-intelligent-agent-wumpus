#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ ! -f "$SCRIPT_DIR/.venv/Scripts/python.exe" ]]; then
  echo "Creating local virtual environment at $SCRIPT_DIR/.venv ..."
  python -m venv "$SCRIPT_DIR/.venv"
fi

source "$SCRIPT_DIR/.venv/Scripts/activate"
export PYTHONPATH="$SCRIPT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

hash_requirements() {
  python - <<'PY' "$1"
import hashlib, pathlib, sys
path = pathlib.Path(sys.argv[1])
print(hashlib.sha256(path.read_bytes()).hexdigest())
PY
}

if [[ -f "$SCRIPT_DIR/requirements.txt" ]]; then
  REQ_HASH_FILE="$SCRIPT_DIR/.venv/.requirements.sha256"
  CURRENT_HASH="$(hash_requirements "$SCRIPT_DIR/requirements.txt")"
  STORED_HASH=""
  if [[ -f "$REQ_HASH_FILE" ]]; then
    STORED_HASH="$(<"$REQ_HASH_FILE")"
  fi

  if [[ -n "${RUN_WUMPUS_FORCE_PIP:-}" || "$CURRENT_HASH" != "$STORED_HASH" ]]; then
    PIP_FLAGS=("--disable-pip-version-check")
    if [[ -z "${RUN_WUMPUS_PIP_VERBOSE:-}" ]]; then
      PIP_FLAGS+=("--quiet")
      echo "Installing dependencies from requirements.txt (quiet mode; set RUN_WUMPUS_PIP_VERBOSE=1 for full logs) ..."
    else
      echo "Installing dependencies from requirements.txt ..."
    fi
    python -m pip install "${PIP_FLAGS[@]}" -r "$SCRIPT_DIR/requirements.txt"
    printf '%s' "$CURRENT_HASH" >"$REQ_HASH_FILE"
  else
    echo "Dependencies already satisfied (hash match). Skipping pip install."
  fi
fi

append_agent_flag=1
for arg in "$@"; do
  if [[ "$arg" == "--agent" || "$arg" == --agent=* ]]; then
    append_agent_flag=0
    break
  fi
done

if [[ $append_agent_flag -eq 1 ]]; then
  set -- "$@" --agent prob
fi

python -m wumpus.runner "$@"
