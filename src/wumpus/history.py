"""Shared data structures for logging episode history."""

from __future__ import annotations

from dataclasses import dataclass

from .environment import Environment, Percept


@dataclass(frozen=True)
class StepSnapshot:
    step: int
    action: str
    percept: Percept
    env: Environment


@dataclass(frozen=True)
class EpisodeStats:
    reward: float
    grabbed_gold: bool
    escaped_with_gold: bool
    shots_fired: int
    wumpus_killed: bool
    unique_cells: int
