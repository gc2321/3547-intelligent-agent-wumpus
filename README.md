# Wumpus World

Python reimplementation of the Russell & Norvig Wumpus World environment. Designed for Windows 11 + Python 3.11, with optional per-episode and aggregate HTML dashboards.

## Quick Start (recommended)
- **Windows PowerShell / CMD**
  ```powershell
  run_wumpus.bat --episodes 1 --width 4 --height 4 --pit-prob 0.2 --hide-map
  ```
- **Git Bash / POSIX shells**
  ```bash
  ./run_wumpus.sh --episodes 1 --width 4 --height 4 --pit-prob 0.2 --hide-map
  ```
Both helper scripts create/activate `.venv`, install requirements, set `PYTHONPATH=src`, and forward any extra flags. Dependency installs run in quiet mode by default; set `RUN_WUMPUS_PIP_VERBOSE=1` before launching to see full pip logs. If you omit `--agent`, the wrappers automatically append `--agent prob` so ProbAgent runs by default, and the aggregate summary now also reports total shots fired plus how many episodes killed the Wumpus.

### Batch examples
- Aggregate metrics + HTML dashboards (quiet console):
  ```powershell
  run_wumpus.bat --episodes 1000 --pit-prob 0.2 --quiet --html-report-dir reports
  ```
  ```bash
  ./run_wumpus.sh --episodes 1000 --pit-prob 0.2 --quiet --html-report-dir reports
  ```
- Aggregate-only (no HTML output):
  ```powershell
  run_wumpus.bat --episodes 1000 --pit-prob 0.2 --quiet
  ```
  ```bash
  ./run_wumpus.sh --episodes 1000 --pit-prob 0.2 --quiet
  ```

## Agent options
- `ProbAgent` (default) — Bayesian belief-state agent that weighs pit/wumpus risk before exploring. Enable explicitly with `--agent prob` (default) if you previously changed agents.
- `MovePlanningAgent` — deterministic pose-tracking agent that plans a safe escape route after grabbing gold: `--agent move`.
- `NaiveAgent` — random action sampler useful for smoke tests: `--agent naive`.

`run_wumpus.bat` / `.sh` automatically append `--agent prob` when you omit `--agent`, so wrapper runs always use the probabilistic agent unless overridden.

**ProbAgent tuning (pit_prob≈0.2):** empirically, `risk_threshold` clusters around two local optima (≈0.35 for ultra-cautious play, ≈0.45 for balanced reward). Current defaults bake in the 0.45 setting along with `risky_threshold=0.67`, `shoot_threshold=0.55`, and `arrow_frontier_payoff_min=1`, which produced the best averages during recent 800-episode sweeps. Use the sweep helpers (`sweep_risk_thresholds.sh`, `sweep_risky_thresholds.sh`, `sweep_shoot_thresholds.sh`, `sweep_arrow_payoff_min.sh`, `sweep_risky_move_limit.sh`) with comma-separated values to retest on different pit densities or grid sizes.

Additional knobs for the late-game policy:

- `--risk-threshold` — death-probability cutoff (default 0.45) for frontier cells ProbAgent still treats as safe.
- `--risky-threshold` — death-probability cutoff (default 0.67) for the weighted risky move the agent may attempt after spending the arrow and exhausting all safe frontiers. Use `sweep_risky_thresholds.sh` to grid-search this parameter.
- `--risky-move-limit` — how many such risky forays can happen before the agent forces an escape plan (default 1). Climbing without gold is now allowed by default so the abort succeeds automatically; pass `--require-gold-to-climb` if you need the legacy rule.
- `--risky-path-weight` — penalty multiplier (default 0.1) that biases the risky-move selector toward closer frontier cells when multiple candidates survive the threshold check.

Example:
```powershell
run_wumpus.bat --episodes 100 --agent prob --quiet --html-report-dir reports
```

## Manual setup (if you skip the helper scripts)
1. `git clone <repo-url> && cd wumpus_py`
2. `python -m venv .venv`
3. Activate the venv:
   - PowerShell: `./.venv/Scripts/Activate.ps1`
   - Command Prompt: `./.venv/Scripts/activate.bat`
   - Git Bash: `source ./.venv/Scripts/activate`
4. `python -m pip install -r requirements.txt`
5. Set `PYTHONPATH=src` for your shell session (PowerShell: `$env:PYTHONPATH="${PWD}/src"`, CMD: `set PYTHONPATH=%CD%\src;%PYTHONPATH%`, Git Bash: `export PYTHONPATH="$PWD/src:$PYTHONPATH"`).

## Running via `python -m wumpus.runner`
- Smoke test (agent only senses its own tile):
  ```powershell
  python -m wumpus.runner --episodes 1 --width 4 --height 4 --pit-prob 0.2 --hide-map
  ```
- Drop `--hide-map` to reveal the entire grid.
- Add `--html-report-dir reports` to write per-episode dashboards plus an `aggregate-*.html` summary.

### Common flags
- `--episodes N` — number of episodes to run.
- `--quiet` — suppress per-step logs while keeping aggregate metrics.
- `--allow-climb-without-gold` — default behavior; kept for completeness if you disabled it earlier in the same command.
- `--require-gold-to-climb` — opt back into the legacy rule that forbids climbing until the agent returns with gold.
- `--seed <int>` — deterministic world generation.
- `--html-report-dir PATH` — output HTML dashboards to `PATH`.

## Percept cheat sheet
- `stench`, `breeze`, `glitter`, `scream` — classic Wumpus cues and arrow feedback.
- `bump` — `True` only when `FORWARD` hits a wall.
- `reward` — base `-1` per action, `-1000` for death, `+1000` for exiting with gold, `-10` for shooting, etc.
