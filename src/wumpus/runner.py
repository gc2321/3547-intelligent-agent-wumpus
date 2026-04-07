"""Command-line runner for the Wumpus World assignment."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from .agents import Agent, MovePlanningAgent, NaiveAgent, ProbAgent
from .config import EnvironmentConfig
from .environment import Action, Coords, Environment, Percept
from .history import EpisodeStats, StepSnapshot
from .report import HtmlReportWriter


def _create_agent(
    agent_name: str,
    config: EnvironmentConfig,
    *,
    risk_threshold: float = 0.55,
    shoot_threshold: float = 0.55,
    arrow_frontier_payoff_min: int = 1,
    risky_threshold: float = 0.35,
    risky_move_limit: int = 1,
    risky_path_cost_weight: float = 0.1,
) -> Agent:
    if agent_name == "naive":
        return NaiveAgent()
    if agent_name == "move":
        return MovePlanningAgent()
    if agent_name == "prob":
        return ProbAgent(
            width=config.width,
            height=config.height,
            pit_prior=config.pit_prob,
            allow_climb_without_gold=config.allow_climb_without_gold,
            risk_threshold=risk_threshold,
            shoot_threshold=shoot_threshold,
            arrow_frontier_payoff_min=arrow_frontier_payoff_min,
            risky_threshold=risky_threshold,
            risky_move_limit=risky_move_limit,
            risky_path_cost_weight=risky_path_cost_weight,
        )
    raise ValueError(f"Unknown agent '{agent_name}'")

def run_episode(
    env: Environment,
    agent: Agent,
    percept: Percept,
    *,
    reveal: bool,
    history: Optional[list[StepSnapshot]] = None,
    quiet: bool = False,
) -> EpisodeStats:
    total_reward = 0.0
    step = 0
    grabbed_gold = env.agent.has_gold
    escaped_with_gold = False
    shots_fired = 0
    wumpus_killed = not env.wumpus_alive
    visited_cells: set[Coords] = {env.agent.location}
    if history is not None:
        history.append(StepSnapshot(step=step, action="START", percept=percept, env=env))
    while True:
        agent, action = agent.next_action(percept)
        if not quiet:
            print(f"Step {step}: action={action.name}")
        env, percept = env.step(action)
        visited_cells.add(env.agent.location)
        if not quiet:
            print(env.visualize(reveal=reveal))
            print(percept.show())
            print()
        if history is not None:
            history.append(
                StepSnapshot(step=step + 1, action=action.name, percept=percept, env=env)
            )
        total_reward += percept.reward
        grabbed_gold = grabbed_gold or env.agent.has_gold
        if action is Action.SHOOT:
            shots_fired += 1
        if percept.scream:
            wumpus_killed = True
        if percept.terminated:
            escaped_with_gold = (
                env.agent.location == Coords(0, 0)
                and env.agent.has_gold
                and env.agent.is_alive
            )
            break
        step += 1
    return EpisodeStats(
        reward=total_reward,
        grabbed_gold=grabbed_gold,
        escaped_with_gold=escaped_with_gold,
        shots_fired=shots_fired,
        wumpus_killed=wumpus_killed,
        unique_cells=len(visited_cells),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Wumpus World environment with a naive agent.")
    parser.add_argument("--width", type=int, default=4)
    parser.add_argument("--height", type=int, default=4)
    parser.add_argument("--pit-prob", type=float, default=0.2)
    parser.add_argument(
        "--allow-climb-without-gold",
        action="store_true",
        dest="allow_climb_without_gold",
        default=None,
        help="Allow the agent to abort and climb even without gold (default behavior).",
    )
    parser.add_argument(
        "--require-gold-to-climb",
        action="store_false",
        dest="allow_climb_without_gold",
        help="Legacy behavior that forbids climbing unless the agent carries gold.",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--hide-map", action="store_true", help="Hides map with hazard and reward in visualization.")
    parser.add_argument(
        "--html-report-dir",
        type=str,
        default=None,
        help="Write scrollable HTML dashboards for each episode (omit this parameter will disable this).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-step logging (still prints aggregate metrics and report paths).",
    )
    parser.add_argument(
        "--agent",
        choices=("prob", "move", "naive"),
        default="prob",
        help="Choose which agent to run: prob=ProbAgent (default), move=MovePlanningAgent, naive=NaiveAgent.",
    )
    parser.add_argument(
        "--risk-threshold",
        type=float,
        default=0.45,
        help="Death-probability cutoff for the probabilistic agent when choosing a frontier cell.",
    )
    parser.add_argument(
        "--shoot-threshold",
        type=float,
        default=0.55,
        help="Minimum posterior probability that a cell holds the Wumpus before firing the arrow.",
    )
    parser.add_argument(
        "--arrow-frontier-payoff-min",
        type=int,
        default=1,
        help="Minimum number of frontier cells improved by an arrow shot before taking it.",
    )
    parser.add_argument(
        "--risky-threshold",
        type=float,
        default=0.67,
        help=(
            "Death-probability cutoff for the weighted risky move once the arrow has been spent."
        ),
    )
    parser.add_argument(
        "--risky-move-limit",
        type=int,
        default=1,
        help=(
            "How many weighted risky moves to allow after shooting the arrow before planning an escape."
        ),
    )
    parser.add_argument(
        "--risky-path-weight",
        type=float,
        default=0.1,
        help="Penalty multiplier for longer paths when scoring risky frontier cells.",
    )
    args = parser.parse_args(argv)

    allow_without_gold = args.allow_climb_without_gold
    if allow_without_gold is None:
        allow_without_gold = True

    config = EnvironmentConfig(
        width=args.width,
        height=args.height,
        pit_prob=args.pit_prob,
        allow_climb_without_gold=allow_without_gold,
        seed=args.seed,
    )

    reveal = not args.hide_map
    #agent: Agent = NaiveAgent()
    html_writer: Optional[HtmlReportWriter] = None
    if args.html_report_dir:
        html_writer = HtmlReportWriter(config=config, reveal=reveal, output_dir=Path(args.html_report_dir))
    total_reward_accum = 0.0
    gold_grab_count = 0
    escaped_with_gold_count = 0
    shots_fired_total = 0
    wumpus_kill_count = 0
    unique_cells_total = 0
    per_episode_rows: list[tuple[int, EpisodeStats]] = []
    for episode in range(args.episodes):
        env, percept = Environment.create(config)
        if not args.quiet:
            print(f"=== Episode {episode + 1} ===")
        agent = _create_agent(
            args.agent,
            config,
            risk_threshold=args.risk_threshold,
            shoot_threshold=args.shoot_threshold,
            arrow_frontier_payoff_min=args.arrow_frontier_payoff_min,
            risky_threshold=args.risky_threshold,
            risky_move_limit=args.risky_move_limit,
            risky_path_cost_weight=args.risky_path_weight,
        )
        history: Optional[list[StepSnapshot]] = [] if html_writer else None
        stats = run_episode(
            env,
            agent,
            percept,
            reveal=reveal,
            history=history,
            quiet=args.quiet,
        )
        if not args.quiet:
            print(f"Episode {episode + 1} total reward: {stats.reward}\n")
        if html_writer is not None and history is not None:
            report_path = html_writer.write(episode + 1, history)
            print(f"Episode {episode + 1} HTML report: {report_path}\n")
        total_reward_accum += stats.reward
        gold_grab_count += int(stats.grabbed_gold)
        escaped_with_gold_count += int(stats.escaped_with_gold)
        shots_fired_total += stats.shots_fired
        wumpus_kill_count += int(stats.wumpus_killed)
        unique_cells_total += stats.unique_cells
        per_episode_rows.append((episode + 1, stats))

    if args.episodes:
        average_reward = total_reward_accum / args.episodes
        print("=== Aggregate Metrics ===")
        print(f"Episodes run: {args.episodes}")
        print(f"Average reward: {average_reward:.2f}")
        print(
            f"Gold grabbed: {gold_grab_count}/{args.episodes}"
        )
        print(
            f"Escaped with gold: {escaped_with_gold_count}/{args.episodes}"
        )
        print(f"Shots fired: {shots_fired_total}")
        print(f"Wumpus killed: {wumpus_kill_count}/{args.episodes}")
        avg_unique_cells = unique_cells_total / args.episodes
        print(f"Average unique cells visited: {avg_unique_cells:.2f}")
        if html_writer is not None:
            aggregate_metrics = {
                "episodes": args.episodes,
                "average_reward": average_reward,
                "total_reward": total_reward_accum,
                "gold_grabbed": gold_grab_count,
                "escaped_with_gold": escaped_with_gold_count,
                "unique_cells_total": unique_cells_total,
                "average_unique_cells": avg_unique_cells,
            }
            aggregate_path = html_writer.write_aggregate_report(
                aggregate_metrics,
                per_episode_rows,
            )
            print(f"Aggregate HTML report: {aggregate_path}\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
