"""Configuration dataclasses for the Python Wumpus World port."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EnvironmentConfig:
    width: int = 4
    height: int = 4
    pit_prob: float = 0.2
    allow_climb_without_gold: bool = True
    seed: int | None = None

    def validated(self) -> "EnvironmentConfig":
        if self.width < 1 or self.height < 1:
            raise ValueError("Grid dimensions must be positive")
        if not 0.0 <= self.pit_prob <= 1.0:
            raise ValueError("pit_prob must be in [0,1]")
        return self
