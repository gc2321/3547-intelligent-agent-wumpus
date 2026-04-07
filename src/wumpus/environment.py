"""Core environment logic for the Wumpus World assignment."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum, auto
from typing import Iterable, Sequence
import random

from .config import EnvironmentConfig


class Orientation(Enum):
    NORTH = auto()
    SOUTH = auto()
    EAST = auto()
    WEST = auto()

    def turn_left(self) -> "Orientation":
        return {
            Orientation.NORTH: Orientation.WEST,
            Orientation.WEST: Orientation.SOUTH,
            Orientation.SOUTH: Orientation.EAST,
            Orientation.EAST: Orientation.NORTH,
        }[self]

    def turn_right(self) -> "Orientation":
        return {
            Orientation.NORTH: Orientation.EAST,
            Orientation.EAST: Orientation.SOUTH,
            Orientation.SOUTH: Orientation.WEST,
            Orientation.WEST: Orientation.NORTH,
        }[self]


class Action(Enum):
    FORWARD = auto()
    TURN_LEFT = auto()
    TURN_RIGHT = auto()
    SHOOT = auto()
    GRAB = auto()
    CLIMB = auto()


@dataclass(frozen=True)
class Coords:
    x: int
    y: int

    def is_adjacent_to(self, other: "Coords") -> bool:
        return (self.x == other.x and abs(self.y - other.y) == 1) or (
            self.y == other.y and abs(self.x - other.x) == 1
        )

    def adjacent_cells(self, width: int, height: int) -> list["Coords"]:
        cells: list[Coords] = []
        if self.x > 0:
            cells.append(Coords(self.x - 1, self.y))
        if self.x < width - 1:
            cells.append(Coords(self.x + 1, self.y))
        if self.y > 0:
            cells.append(Coords(self.x, self.y - 1))
        if self.y < height - 1:
            cells.append(Coords(self.x, self.y + 1))
        return cells


@dataclass(frozen=True)
class Percept:
    stench: bool
    breeze: bool
    glitter: bool
    bump: bool
    scream: bool
    terminated: bool
    reward: float

    def show(self) -> str:
        return (
            f"stench:{self.stench} breeze:{self.breeze} glitter:{self.glitter} "
            f"bump:{self.bump} scream:{self.scream} terminated:{self.terminated} "
            f"reward:{self.reward}"
        )


@dataclass(frozen=True)
class AgentState:
    location: Coords = Coords(0, 0)
    orientation: Orientation = Orientation.EAST
    has_gold: bool = False
    has_arrow: bool = True
    is_alive: bool = True

    def turn_left(self) -> "AgentState":
        return replace(self, orientation=self.orientation.turn_left())

    def turn_right(self) -> "AgentState":
        return replace(self, orientation=self.orientation.turn_right())

    def forward(self, width: int, height: int) -> tuple["AgentState", bool]:
        dx, dy = {
            Orientation.NORTH: (0, 1),
            Orientation.SOUTH: (0, -1),
            Orientation.EAST: (1, 0),
            Orientation.WEST: (-1, 0),
        }[self.orientation]
        next_x = self.location.x + dx
        next_y = self.location.y + dy
        if 0 <= next_x < width and 0 <= next_y < height:
            return replace(self, location=Coords(next_x, next_y)), False
        return self, True  # bump into wall


@dataclass(frozen=True)
class Environment:
    config: EnvironmentConfig
    agent: AgentState
    pit_locations: frozenset[Coords]
    terminated: bool
    wumpus_location: Coords
    wumpus_alive: bool
    gold_location: Coords | None
    rng_state: tuple[int, ...] | None = None

    @classmethod
    def create(cls, config: EnvironmentConfig) -> tuple["Environment", Percept]:
        cfg = config.validated()
        rng = random.Random(cfg.seed)

        def random_location_except_origin() -> Coords:
            while True:
                coords = Coords(rng.randrange(cfg.width), rng.randrange(cfg.height))
                if coords != Coords(0, 0):
                    return coords

        pits: set[Coords] = set()
        for x in range(cfg.width):
            for y in range(cfg.height):
                if (x, y) == (0, 0):
                    continue
                if rng.random() < cfg.pit_prob:
                    pits.add(Coords(x, y))

        env = cls(
            config=cfg,
            agent=AgentState(),
            pit_locations=frozenset(pits),
            terminated=False,
            wumpus_location=random_location_except_origin(),
            wumpus_alive=True,
            gold_location=random_location_except_origin(),
            rng_state=rng.getstate(),
        )
        return env, env._percept(bump=False, scream=False, reward=0.0)


    def step(self, action: Action) -> tuple["Environment", Percept]:
        if self.terminated:
            return self, Percept(False, False, False, False, False, True, 0.0)

        reward = -1.0  # baseline cost per action
        bump = False
        scream = False
        next_agent = self.agent
        next_gold_location = self.gold_location
        next_wumpus_alive = self.wumpus_alive
        terminated = self.terminated

        if action is Action.FORWARD:
            moved, bump = self.agent.forward(self.config.width, self.config.height)
            next_agent = moved
            death = self._is_wumpus_at(moved.location) and self.wumpus_alive
            death = death or self._is_pit_at(moved.location)
            if death:
                next_agent = replace(moved, is_alive=False)
                terminated = True
                reward += -1000.0
        elif action is Action.TURN_LEFT:
            next_agent = self.agent.turn_left()
        elif action is Action.TURN_RIGHT:
            next_agent = self.agent.turn_right()
        elif action is Action.GRAB:
            if self._is_gold_at(self.agent.location):
                next_agent = replace(self.agent, has_gold=True)
                next_gold_location = None
        elif action is Action.SHOOT:
            if self.agent.has_arrow:
                next_agent = replace(self.agent, has_arrow=False)
                reward += -10.0
                if self._wumpus_in_line_of_fire():
                    next_wumpus_alive = False
                    scream = True
            else:
                next_agent = self.agent  # no change
        elif action is Action.CLIMB:
            at_start = self.agent.location == Coords(0, 0)
            success = at_start and self.agent.has_gold
            if success or (self.config.allow_climb_without_gold and at_start):
                terminated = True
            if success:
                reward += 1000.0
        else:
            raise ValueError(f"Unhandled action {action}")

        if next_agent.has_gold and next_gold_location is not None:
            next_gold_location = next_agent.location

        next_env = replace(
            self,
            agent=next_agent,
            gold_location=next_gold_location,
            wumpus_alive=next_wumpus_alive,
            terminated=terminated or not next_agent.is_alive,
        )

        percept = next_env._percept(bump=bump, scream=scream, reward=reward)
        return next_env, percept


    def _is_pit_at(self, coords: Coords) -> bool:
        return coords in self.pit_locations

    def _is_wumpus_at(self, coords: Coords) -> bool:
        return coords == self.wumpus_location

    def _is_gold_at(self, coords: Coords) -> bool:
        return self.gold_location == coords

    def _is_breeze(self) -> bool:
        return any(cell in self.pit_locations for cell in self.agent.location.adjacent_cells(self.config.width, self.config.height))

    def _is_stench(self) -> bool:
        return self.agent.location == self.wumpus_location or self.agent.location.is_adjacent_to(self.wumpus_location)

    def _is_glitter(self) -> bool:
        return self._is_gold_at(self.agent.location)

    def _wumpus_in_line_of_fire(self) -> bool:
        if not self.wumpus_alive:
            return False
        agent_x, agent_y = self.agent.location.x, self.agent.location.y
        w_x, w_y = self.wumpus_location.x, self.wumpus_location.y
        if self.agent.orientation is Orientation.WEST:
            return agent_y == w_y and agent_x > w_x
        if self.agent.orientation is Orientation.EAST:
            return agent_y == w_y and agent_x < w_x
        if self.agent.orientation is Orientation.SOUTH:
            return agent_x == w_x and agent_y > w_y
        if self.agent.orientation is Orientation.NORTH:
            return agent_x == w_x and agent_y < w_y
        return False

    def _percept(self, *, bump: bool, scream: bool, reward: float) -> Percept:
        return Percept(
            stench=self._is_stench(),
            breeze=self._is_breeze(),
            glitter=self._is_glitter(),
            bump=bump,
            scream=scream,
            terminated=self.terminated or not self.agent.is_alive,
            reward=reward,
        )

    # visualization

    def visualize(self, reveal: bool = True) -> str:
        rows: list[str] = []
        w_symbol = "W" if self.wumpus_alive else "w"
        agent_icon = {
            Orientation.NORTH: "^",
            Orientation.SOUTH: "v",
            Orientation.EAST: ">",
            Orientation.WEST: "<",
        }[self.agent.orientation]
        for y in range(self.config.height - 1, -1, -1):
            cells: list[str] = []
            for x in range(self.config.width):
                coords = Coords(x, y)
                agent_here = agent_icon if coords == self.agent.location else " "
                pit = "P" if reveal and self._is_pit_at(coords) else " "
                gold = "G" if reveal and self._is_gold_at(coords) else " "
                wumpus = w_symbol if reveal and self._is_wumpus_at(coords) else " "
                cells.append(f"{agent_here}{pit}{gold}{wumpus}")
            rows.append("|".join(cells))
        return "\n".join(rows)
