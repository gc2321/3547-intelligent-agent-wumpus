"""Agent implementations for the Wumpus World assignment."""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Iterable, Protocol

from .environment import Action, Coords, Orientation, Percept
from .prob_models import EvidenceSnapshot, HazardModelSuite, HazardPosterior


class Agent(Protocol):
    def next_action(self, percept: Percept) -> tuple["Agent", Action]:
        ...


@dataclass
class NaiveAgent:
    rng: random.Random = field(default_factory=random.Random)

    def next_action(self, percept: Percept) -> tuple["NaiveAgent", Action]:
        del percept  # naive agent ignores percepts
        action = self.rng.choice(list(Action))
        return self, action


@dataclass
class MovePlanningAgent:
    rng: random.Random = field(default_factory=random.Random)
    holding_gold: bool = False
    escape_plan: Deque[Action] = field(default_factory=deque)
    location: Coords = field(default_factory=lambda: Coords(0, 0))
    orientation: Orientation = Orientation.EAST
    visited_safe: set[Coords] = field(default_factory=lambda: {Coords(0, 0)})
    
    # previous action: to know which is a safe location for escape plan, also which not to re-add for the next turn
    previous_action: Action | None = None

    _RANDOM_ACTIONS: tuple[Action, ...] = (
        Action.FORWARD,
        Action.TURN_LEFT,
        Action.TURN_RIGHT,
        Action.SHOOT,
    )

    def next_action(self, percept: Percept) -> tuple["MovePlanningAgent", Action]:
        # carry last turn's pose update forward before picking anything new
        self._apply_previous_action(percept)

        # execute escape plan
        if self.escape_plan:
            action = self.escape_plan.popleft()
            self.previous_action = action
            return self, action

        if percept.glitter and not self.holding_gold:
            self.holding_gold = True
            planned_actions = self._plan_escape_route()
            self.escape_plan = deque(planned_actions)
            action = Action.GRAB
            self.previous_action = action
            return self, action

        action = self.rng.choice(self._RANDOM_ACTIONS)
        self.previous_action = action
        return self, action

    def _apply_previous_action(self, percept: Percept) -> None:
        if self.previous_action is None:
            self.visited_safe.add(self.location)
            return

        action = self.previous_action
        if action is Action.TURN_LEFT:
            self.orientation = self.orientation.turn_left()
        elif action is Action.TURN_RIGHT:
            self.orientation = self.orientation.turn_right()
        elif action is Action.FORWARD:
            if not percept.bump:
                self.location = self._forward_coords(self.location, self.orientation)
        # GRAB, SHOOT, and CLIMB do not change pose

        self.previous_action = None
        self.visited_safe.add(self.location)

    def _forward_coords(self, location: Coords, orientation: Orientation) -> Coords:
        dx, dy = {
            Orientation.NORTH: (0, 1),
            Orientation.SOUTH: (0, -1),
            Orientation.EAST: (1, 0),
            Orientation.WEST: (-1, 0),
        }[orientation]
        return Coords(location.x + dx, location.y + dy)

    def _plan_escape_route(self) -> list[Action]:
        path = self._bfs_path_to_origin()
        if path is None:
            return []
        return path + [Action.CLIMB]

    def _bfs_path_to_origin(self) -> list[Action] | None:
        return self._bfs_path(Coords(0, 0), allowed=None)

    def _bfs_path(
        self,
        goal: Coords,
        *,
        allowed: set[Coords] | None,
        trim_terminal_turns: bool = True,
    ) -> list[Action] | None:
        start_state = (self.location, self.orientation)
        frontier: Deque[tuple[tuple[Coords, Orientation], list[Action]]] = deque()
        frontier.append((start_state, []))
        visited: set[tuple[Coords, Orientation]] = {start_state}

        while frontier:
            (location, orientation), actions = frontier.popleft()
            if location == goal:
                if trim_terminal_turns:
                    trimmed = list(actions)
                    while trimmed and trimmed[-1] in (Action.TURN_LEFT, Action.TURN_RIGHT):
                        trimmed.pop()
                    return trimmed
                return actions

            for action, next_state in self._successors(location, orientation, allowed):
                if next_state in visited:
                    continue
                visited.add(next_state)
                frontier.append((next_state, actions + [action]))

        return None

    def _successors(
        self,
        location: Coords,
        orientation: Orientation,
        allowed: set[Coords] | None = None,
    ) -> list[tuple[Action, tuple[Coords, Orientation]]]:
        successors: list[tuple[Action, tuple[Coords, Orientation]]] = []

        # offer to turn left or right regardless of whether it's actually useful
        left_orientation = orientation.turn_left()
        successors.append((Action.TURN_LEFT, (location, left_orientation)))

        right_orientation = orientation.turn_right()
        successors.append((Action.TURN_RIGHT, (location, right_orientation)))

        # move forward if the next location is known to be safe
        next_coords = self._forward_coords(location, orientation)
        allowed_forward = self.visited_safe if allowed is None else allowed
        if next_coords in allowed_forward:
            successors.append((Action.FORWARD, (next_coords, orientation)))

        return successors


@dataclass
class ProbAgent(MovePlanningAgent):
    width: int = 4
    height: int = 4
    pit_prior: float = 0.2
    risk_threshold: float = 0.45  # tuned for pit_prob≈0.2
    shoot_threshold: float = 0.55  # empirically best for pit_prob≈0.2
    arrow_frontier_payoff_min: int = 1  # empirically best trade-off for pit_prob≈0.2
    risky_threshold: float = 0.67  # max death probability for post-arrow risky moves, empirically best for pit_prob≈0.2
    risky_move_limit: int = 1  # how many risky moves before forcing an escape, empirically best for pit_prob≈0.2
    risky_path_cost_weight: float = 0.1  # penalty weight for long risky paths, empirically best for pit_prob≈0.2
    allow_climb_without_gold: bool = False
    hazard_models: HazardModelSuite = field(init=False)
    navigation_plan: Deque[Action] = field(default_factory=deque)
    breezes: dict[Coords, bool] = field(default_factory=dict)
    stenches: dict[Coords, bool] = field(default_factory=dict)
    confirmed_pits: set[Coords] = field(default_factory=set)
    impossible_wumpus: set[Coords] = field(default_factory=set)
    scream_heard: bool = False
    arrow_available: bool = True
    _pending_arrow_cells: tuple[Coords, ...] | None = None
    risky_moves_taken: int = 0
    escape_after_risky: bool = False
    abort_mode: bool = False

    def __post_init__(self) -> None:
        self.hazard_models = HazardModelSuite(self.width, self.height, self.pit_prior)

    def next_action(self, percept: Percept) -> tuple["ProbAgent", Action]:
        self._apply_previous_action(percept)
        self._ingest_percept(percept)

        if not self.navigation_plan and self.escape_after_risky:
            self.escape_after_risky = False
            self.escape_plan = deque(self._plan_escape_route())

        if self.escape_plan:
            return self._finalize_action(self.escape_plan.popleft())

        if percept.glitter and not self.holding_gold:
            self.holding_gold = True
            self.navigation_plan.clear()
            self.escape_plan = deque(self._plan_escape_route())
            return self._finalize_action(Action.GRAB)

        if self.navigation_plan:
            return self._finalize_action(self.navigation_plan.popleft())

        hazard = self._compute_hazard_posterior()
        frontier_cells = self._collect_frontier_cells()

        safe_plan = self._plan_to_best_frontier(hazard, frontier_cells=frontier_cells)
        if safe_plan:
            self.navigation_plan = deque(safe_plan)
            return self._finalize_action(self.navigation_plan.popleft())

        if (not self.holding_gold) and self.arrow_available:
            arrow_plan = self._plan_arrow_shot(hazard, frontier_cells)
            if arrow_plan:
                self.navigation_plan = deque(arrow_plan)
                return self._finalize_action(self.navigation_plan.popleft())

        can_take_weighted_risk = (
            safe_plan is None
            and not self.arrow_available
            and not self.holding_gold
            and (
                not self.allow_climb_without_gold
                or self.risky_moves_taken < self.risky_move_limit
            )
        )
        if can_take_weighted_risk:
            risky_plan = self._plan_weighted_risky_frontier(hazard, frontier_cells)
            if risky_plan:
                self.risky_moves_taken += 1
                if (
                    self.allow_climb_without_gold
                    and self.risky_moves_taken >= self.risky_move_limit
                ):
                    self.escape_after_risky = True
                    self.abort_mode = True
                self.navigation_plan = deque(risky_plan)
                return self._finalize_action(self.navigation_plan.popleft())
            if self.allow_climb_without_gold:
                escape_action = self._start_escape_sequence()
                if escape_action is not None:
                    return self._finalize_action(escape_action)

        if self.allow_climb_without_gold and not self.abort_mode:
            escape_action = self._start_escape_sequence()
            if escape_action is not None:
                return self._finalize_action(escape_action)

        if self.location == Coords(0, 0) and self._can_climb_now():
            return self._finalize_action(Action.CLIMB)

        if self._can_climb_now():
            self.navigation_plan.clear()
            self.escape_plan = deque(self._plan_escape_route())
            if self.escape_plan:
                return self._finalize_action(self.escape_plan.popleft())

        return self._finalize_action(Action.TURN_LEFT)

    def _can_climb_now(self) -> bool:
        if self.holding_gold:
            return True
        return self.allow_climb_without_gold and self.abort_mode

    def _finalize_action(self, action: Action) -> tuple["ProbAgent", Action]:
        # remember the selection so `_apply_previous_action` can update pose next turn.
        self.previous_action = action
        if action is Action.SHOOT and self.arrow_available:
            self.arrow_available = False
            self._pending_arrow_cells = self._arrow_line_of_fire(self.location, self.orientation)
        return self, action

    def _ingest_percept(self, percept: Percept) -> None:
        if self._pending_arrow_cells is not None:
            if not percept.scream:
                self.impossible_wumpus.update(self._pending_arrow_cells)
            self._pending_arrow_cells = None

        if percept.scream:
            self.scream_heard = True

        self.breezes[self.location] = percept.breeze
        self.stenches[self.location] = percept.stench

    def _compute_hazard_posterior(self) -> HazardPosterior:
        # consolidate local evidence into an immutable snapshot for model caching.
        snapshot = EvidenceSnapshot.from_dicts(
            safe_cells=self.visited_safe,
            breezes=self.breezes,
            stenches=self.stenches,
            confirmed_pits=self.confirmed_pits,
            impossible_wumpus=self.impossible_wumpus,
            scream_heard=self.scream_heard,
        )
        return self.hazard_models.posterior(snapshot)

    def _collect_frontier_cells(self) -> set[Coords]:
        # frontier cells border -- cells have not been evaluated yet.
        frontier: set[Coords] = set()
        for cell in self.visited_safe:
            for neighbor in cell.adjacent_cells(self.width, self.height):
                if neighbor in self.visited_safe or neighbor in self.confirmed_pits:
                    continue
                frontier.add(neighbor)
        return frontier

    def _plan_to_best_frontier(
        self,
        hazard: HazardPosterior,
        *,
        frontier_cells: set[Coords] | None = None,
        allow_risky: bool = False,
    ) -> list[Action] | None:
        choices = frontier_cells if frontier_cells is not None else self._collect_frontier_cells()
        if not choices:
            return None

        # track best candidate using (safety, path cost, coordinates) for deterministic tie-breaks.
        best_plan: list[Action] | None = None
        best_key: tuple[float, int, int, int] | None = None

        safe_base = set(self.visited_safe)
        for cell in choices:
            allowed = set(safe_base)
            allowed.add(cell)
            path = self._bfs_path(cell, allowed=allowed, trim_terminal_turns=False)
            if not path:
                continue

            safety = hazard.safety(cell)
            death_prob = 1.0 - safety
            if not allow_risky and death_prob > self.risk_threshold:
                continue

            key = (-safety, len(path), cell.x, cell.y)
            if best_key is None or key < best_key:
                best_key = key
                best_plan = path

        return best_plan

    def _start_escape_sequence(self) -> Action | None:
        plan = self._plan_escape_route()
        if not plan:
            return None
        self.escape_plan = deque(plan)
        self.abort_mode = True
        return self.escape_plan.popleft() if self.escape_plan else None

    def _plan_weighted_risky_frontier(
        self,
        hazard: HazardPosterior,
        frontier_cells: set[Coords],
    ) -> list[Action] | None:
        if not frontier_cells:
            return None

        safe_base = set(self.visited_safe)
        best_plan: list[Action] | None = None
        best_score: float | None = None

        for cell in frontier_cells:
            allowed = set(safe_base)
            allowed.add(cell)
            path = self._bfs_path(cell, allowed=allowed, trim_terminal_turns=False)
            if not path:
                continue

            death_prob = 1.0 - hazard.safety(cell)
            if death_prob >= self.risky_threshold:
                continue

            cost = len(path)
            score = death_prob + self.risky_path_cost_weight * cost
            if best_score is None or score < best_score:
                best_score = score
                best_plan = path

        return best_plan

    def _plan_arrow_shot(
        self,
        hazard: HazardPosterior,
        frontier_cells: set[Coords],
    ) -> list[Action] | None:
        if not self.arrow_available or self.scream_heard:
            return None

        target = None
        best_prob = 0.0
        for cell, prob in hazard.wumpus_probabilities.items():
            if prob > best_prob:
                target = cell
                best_prob = prob

        if target is None or best_prob < self.shoot_threshold:
            return None

        payoff = sum(
            1
            for cell in frontier_cells
            if cell == target or cell.is_adjacent_to(target)
        )
        if payoff < self.arrow_frontier_payoff_min:
            return None

        allowed = set(self.visited_safe)
        best_plan: list[Action] | None = None
        best_key: tuple[int, int] | None = None

        for vantage in self._shootable_vantage_points(target):
            path = self._bfs_path(vantage, allowed=allowed, trim_terminal_turns=False)
            if path is None:
                continue
            _, end_orientation = self._pose_after_actions(
                self.location,
                self.orientation,
                path,
            )
            orientation = self._orientation_toward(vantage, target)
            if orientation is None:
                continue
            turns = self._minimal_turn_sequence(end_orientation, orientation)
            plan = list(path) + turns + [Action.SHOOT]
            key = (len(path), len(turns))
            if best_key is None or key < best_key:
                best_key = key
                best_plan = plan

        return best_plan

    def _orientation_toward(self, source: Coords, target: Coords) -> Orientation | None:
        if target.x == source.x:
            if target.y > source.y:
                return Orientation.NORTH
            if target.y < source.y:
                return Orientation.SOUTH
        if target.y == source.y:
            if target.x > source.x:
                return Orientation.EAST
            if target.x < source.x:
                return Orientation.WEST
        return None

    def _minimal_turn_sequence(
        self, start_orientation: Orientation, target_orientation: Orientation
    ) -> list[Action]:
        order = [Orientation.NORTH, Orientation.EAST, Orientation.SOUTH, Orientation.WEST]
        current_idx = order.index(start_orientation)
        target_idx = order.index(target_orientation)
        diff = (target_idx - current_idx) % 4
        if diff == 0:
            return []
        if diff == 1:
            return [Action.TURN_RIGHT]
        if diff == 2:
            return [Action.TURN_RIGHT, Action.TURN_RIGHT]
        return [Action.TURN_LEFT]

    def _shootable_vantage_points(self, target: Coords) -> tuple[Coords, ...]:
        candidates = [
            cell
            for cell in self.visited_safe
            if cell.x == target.x or cell.y == target.y
        ]
        candidates.sort(key=lambda c: (abs(c.x - self.location.x) + abs(c.y - self.location.y), c.x, c.y))
        return tuple(candidates)

    def _pose_after_actions(
        self,
        start_location: Coords,
        start_orientation: Orientation,
        actions: Iterable[Action],
    ) -> tuple[Coords, Orientation]:
        location = start_location
        orientation = start_orientation
        for action in actions:
            if action is Action.TURN_LEFT:
                orientation = orientation.turn_left()
            elif action is Action.TURN_RIGHT:
                orientation = orientation.turn_right()
            elif action is Action.FORWARD:
                location = self._forward_coords(location, orientation)
        return location, orientation

    def _arrow_line_of_fire(self, location: Coords, orientation: Orientation) -> tuple[Coords, ...]:
        # precompute the straight-line path the arrow will travel
        dx, dy = {
            Orientation.NORTH: (0, 1),
            Orientation.SOUTH: (0, -1),
            Orientation.EAST: (1, 0),
            Orientation.WEST: (-1, 0),
        }[orientation]
        cells: list[Coords] = []
        x, y = location.x + dx, location.y + dy
        while 0 <= x < self.width and 0 <= y < self.height:
            cells.append(Coords(x, y))
            x += dx
            y += dy
        return tuple(cells)
