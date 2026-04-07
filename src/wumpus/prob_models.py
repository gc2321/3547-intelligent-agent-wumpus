"""Bayesian network helpers for probabilistic Wumpus agents."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Iterable, Mapping
import warnings

import numpy as np
from pomegranate.bayesian_network import BayesianNetwork
from pomegranate.distributions import Categorical, ConditionalCategorical

from .environment import Coords

warnings.filterwarnings(
    "ignore",
    message=r"The PyTorch API of MaskedTensors.*prototype stage",
    category=UserWarning,
)


def _bool_to_int(value: bool) -> int:
    return 1 if value else 0


@dataclass(frozen=True)
class ObservationVector:
    """Wrapper around the masked tensor format expected by Pomegranate."""

    values: tuple[int, ...]
    mask: tuple[bool, ...]

    def as_masked_tensor(self):  # type: ignore[override]
        """Return a torch.masked.MaskedTensor lazily to avoid hard dependency."""

        try:
            import torch
        except ModuleNotFoundError as exc:  # pragma: no cover - runtime guard
            raise RuntimeError(
                "PyTorch is required to query the probabilistic models. "
                "Install torch>=2.1 for your platform."
            ) from exc

        data = torch.tensor([self.values], dtype=torch.int64)
        mask = torch.tensor([self.mask], dtype=torch.bool)
        return torch.masked.MaskedTensor(data, mask)


@dataclass(frozen=True)
class GridIndexer:
    width: int
    height: int
    origin: Coords = Coords(0, 0)

    def all_cells(self) -> tuple[Coords, ...]:
        return tuple(Coords(x, y) for x in range(self.width) for y in range(self.height))

    def hazard_cells(self) -> tuple[Coords, ...]:
        # (0,0) — i.e., (1,1) is guaranteed safe in this environment, so exclude it from hazard modeling.
        return tuple(cell for cell in self.all_cells() if cell != self.origin)

    def adjacent(self, coords: Coords) -> tuple[Coords, ...]:
        return tuple(coords.adjacent_cells(self.width, self.height))


def _or_truth_table(num_parents: int) -> list:
    if num_parents <= 0:
        raise ValueError("OR truth table requires at least one parent")

    shape = [2] * (num_parents + 1)
    table = np.zeros(shape, dtype=float)
    for combo in product((0, 1), repeat=num_parents):
        has_true = any(combo)
        table[combo + (0,)] = 1.0 - float(has_true)
        table[combo + (1,)] = float(has_true)
    return table.tolist()


def _build_breeze_distribution(num_parents: int):
    if num_parents == 0:
        return Categorical([[1.0, 0.0]])
    return ConditionalCategorical([_or_truth_table(num_parents)])


def _build_predicate(prior_true: float) -> Categorical:
    return Categorical([[1.0 - prior_true, prior_true]])


@dataclass
class PitBreezeNetwork:
    grid: GridIndexer
    pit_prior: float
    model: BayesianNetwork = field(init=False)
    pit_indices: dict[Coords, int] = field(init=False, default_factory=dict)
    breeze_indices: dict[Coords, int] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        variables: list = []
        edges: list[tuple[object, object]] = []
        pit_nodes: dict[Coords, object] = {}

        for coords in self.grid.hazard_cells():
            dist = _build_predicate(self.pit_prior)
            self.pit_indices[coords] = len(variables)
            variables.append(dist)
            pit_nodes[coords] = dist

        for coords in self.grid.all_cells():
            parents = [pit_nodes[p] for p in self.grid.adjacent(coords) if p in pit_nodes]
            dist = _build_breeze_distribution(len(parents))
            self.breeze_indices[coords] = len(variables)
            variables.append(dist)
            for parent in parents:
                edges.append((parent, dist))

        self.model = BayesianNetwork(variables, edges)

    @property
    def variable_count(self) -> int:
        return len(self.pit_indices) + len(self.breeze_indices)

    def _encode_observation(
        self,
        pit_assignments: Mapping[Coords, bool],
        breeze_assignments: Mapping[Coords, bool],
    ) -> ObservationVector:
        values = [-1] * self.variable_count
        mask = [False] * self.variable_count

        for coords, value in pit_assignments.items():
            idx = self.pit_indices.get(coords)
            if idx is None:
                continue
            values[idx] = _bool_to_int(value)
            mask[idx] = True

        for coords, value in breeze_assignments.items():
            idx = self.breeze_indices.get(coords)
            if idx is None:
                continue
            values[idx] = _bool_to_int(value)
            mask[idx] = True

        return ObservationVector(tuple(values), tuple(mask))

    def posterior(
        self,
        pit_assignments: Mapping[Coords, bool],
        breeze_assignments: Mapping[Coords, bool],
    ) -> dict[Coords, float]:
        observation = self._encode_observation(pit_assignments, breeze_assignments)
        tensors = self.model.predict_proba(observation.as_masked_tensor())
        pit_probs: dict[Coords, float] = {}
        for coords, idx in self.pit_indices.items():
            tensor = tensors[idx]
            pit_probs[coords] = float(tensor[0][1].item())
        return pit_probs


@dataclass
class WumpusStenchNetwork:
    grid: GridIndexer
    model: BayesianNetwork = field(init=False)
    wumpus_states: tuple[Coords, ...] = field(init=False)
    stench_indices: dict[Coords, int] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        self.wumpus_states = self.grid.hazard_cells()
        if not self.wumpus_states:
            raise ValueError("Grid must have at least one non-origin cell for the Wumpus")

        prior = [1.0 / len(self.wumpus_states)] * len(self.wumpus_states)
        wumpus_dist = Categorical([prior])

        variables: list = [wumpus_dist]
        edges: list[tuple[object, object]] = []

        for coords in self.grid.all_cells():
            rows = []
            for candidate in self.wumpus_states:
                has_stench = candidate == coords or candidate.is_adjacent_to(coords)
                rows.append([1.0 - float(has_stench), float(has_stench)])
            dist = ConditionalCategorical([rows])
            self.stench_indices[coords] = len(variables)
            variables.append(dist)
            edges.append((wumpus_dist, dist))

        self.model = BayesianNetwork(variables, edges)

    @property
    def variable_count(self) -> int:
        return 1 + len(self.stench_indices)

    def _encode_observation(self, stench_assignments: Mapping[Coords, bool]) -> ObservationVector:
        values = [-1] * self.variable_count
        mask = [False] * self.variable_count

        for coords, value in stench_assignments.items():
            idx = self.stench_indices.get(coords)
            if idx is None:
                continue
            values[idx] = _bool_to_int(value)
            mask[idx] = True

        return ObservationVector(tuple(values), tuple(mask))

    def posterior(
        self,
        stench_assignments: Mapping[Coords, bool],
        forbidden_states: Iterable[Coords] = (),
        wumpus_dead: bool = False,
    ) -> dict[Coords, float]:
        if wumpus_dead:
            return {state: 0.0 for state in self.wumpus_states}

        observation = self._encode_observation(stench_assignments)
        tensors = self.model.predict_proba(observation.as_masked_tensor())
        posterior_tensor = tensors[0][0]
        probabilities = {
            state: float(posterior_tensor[idx].item()) for idx, state in enumerate(self.wumpus_states)
        }

        forbidden = set(forbidden_states)
        if forbidden:
            for cell in forbidden:
                if cell in probabilities:
                    probabilities[cell] = 0.0
            total = sum(probabilities.values())
            if total > 0.0:
                for cell in probabilities:
                    probabilities[cell] /= total
            else:
                count = len(probabilities)
                if count:
                    fallback = 1.0 / count
                    for cell in probabilities:
                        probabilities[cell] = fallback

        return probabilities


@dataclass(frozen=True)
class EvidenceSnapshot:
    safe_cells: frozenset[Coords] = field(default_factory=frozenset)
    confirmed_pits: frozenset[Coords] = field(default_factory=frozenset)
    breezes: frozenset[tuple[Coords, bool]] = field(default_factory=frozenset)
    stenches: frozenset[tuple[Coords, bool]] = field(default_factory=frozenset)
    impossible_wumpus: frozenset[Coords] = field(default_factory=frozenset)
    scream_heard: bool = False

    @staticmethod
    def from_dicts(
        *,
        safe_cells: Iterable[Coords],
        breezes: Mapping[Coords, bool],
        stenches: Mapping[Coords, bool],
        confirmed_pits: Iterable[Coords] | None = None,
        impossible_wumpus: Iterable[Coords] | None = None,
        scream_heard: bool = False,
    ) -> "EvidenceSnapshot":
        return EvidenceSnapshot(
            safe_cells=frozenset(safe_cells),
            confirmed_pits=frozenset(confirmed_pits or ()),
            breezes=frozenset(breezes.items()),
            stenches=frozenset(stenches.items()),
            impossible_wumpus=frozenset(impossible_wumpus or ()),
            scream_heard=scream_heard,
        )


@dataclass(frozen=True)
class HazardPosterior:
    pit_probabilities: dict[Coords, float]
    wumpus_probabilities: dict[Coords, float]

    def safety(self, coords: Coords) -> float:
        pit_prob = self.pit_probabilities.get(coords, 0.0)
        wumpus_prob = self.wumpus_probabilities.get(coords, 0.0)
        return (1.0 - pit_prob) * (1.0 - wumpus_prob)


@dataclass
class HazardModelSuite:
    width: int
    height: int
    pit_prior: float
    grid: GridIndexer = field(init=False)
    pit_model: PitBreezeNetwork = field(init=False)
    wumpus_model: WumpusStenchNetwork = field(init=False)
    _posterior_cache: dict[EvidenceSnapshot, HazardPosterior] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        self.grid = GridIndexer(self.width, self.height)
        self.pit_model = PitBreezeNetwork(self.grid, self.pit_prior)
        self.wumpus_model = WumpusStenchNetwork(self.grid)

    def posterior(self, evidence: EvidenceSnapshot) -> HazardPosterior:
        cached = self._posterior_cache.get(evidence)
        if cached is not None:
            return cached

        pit_assignments: dict[Coords, bool] = {
            coords: False for coords in evidence.safe_cells
        }
        pit_assignments.update({coords: True for coords in evidence.confirmed_pits})

        breeze_map: dict[Coords, bool] = dict(evidence.breezes)
        pit_probs = self.pit_model.posterior(pit_assignments, breeze_map)

        stench_map: dict[Coords, bool] = dict(evidence.stenches)
        forbidden_wumpus = set(evidence.impossible_wumpus) | set(evidence.safe_cells)
        wumpus_probs = self.wumpus_model.posterior(
            stench_map,
            forbidden_states=forbidden_wumpus,
            wumpus_dead=evidence.scream_heard,
        )

        posterior = HazardPosterior(pit_probs, wumpus_probs)
        self._posterior_cache[evidence] = posterior
        return posterior
