from __future__ import annotations

import random
from dataclasses import dataclass

from .genome import Genome, circular_offsets
from .simulation import ChallengeConfig, stable_core


MOTIFS: dict[str, tuple[tuple[int, int], ...]] = {
    "block": ((0, 0), (1, 0), (0, 1), (1, 1)),
    "beehive": ((1, 0), (2, 0), (0, 1), (3, 1), (1, 2), (2, 2)),
    "loaf": ((1, 0), (2, 0), (0, 1), (3, 1), (1, 2), (3, 2), (2, 3)),
    "boat": ((0, 0), (1, 0), (0, 1), (2, 1), (1, 2)),
    "tub": ((1, 0), (0, 1), (2, 1), (1, 2)),
    "blinker_h": ((0, 0), (1, 0), (2, 0)),
    "blinker_v": ((0, 0), (0, 1), (0, 2)),
    "wall_4": ((0, 0), (1, 0), (2, 0), (3, 0)),
    "wall_6": ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0)),
    "eater_like": (
        (0, 0),
        (1, 0),
        (0, 1),
        (2, 1),
        (2, 2),
        (3, 2),
        (3, 3),
    ),
}


@dataclass(frozen=True)
class MotifPlacement:
    name: str
    x: int
    y: int

    def cells(self) -> frozenset[tuple[int, int]]:
        return frozenset((self.x + dx, self.y + dy) for dx, dy in MOTIFS[self.name])

    def to_dict(self) -> dict[str, int | str]:
        return {"name": self.name, "x": self.x, "y": self.y}

    @classmethod
    def from_dict(cls, payload: dict[str, int | str]) -> "MotifPlacement":
        return cls(str(payload["name"]), int(payload["x"]), int(payload["y"]))


@dataclass(frozen=True)
class MotifGenome:
    placements: tuple[MotifPlacement, ...]

    @classmethod
    def random(
        cls,
        config: ChallengeConfig,
        rng: random.Random,
        min_motifs: int,
        max_motifs: int,
    ) -> "MotifGenome":
        count = rng.randint(min_motifs, max_motifs)
        placements = [
            random_placement(config, rng)
            for _ in range(count)
        ]
        return cls(tuple(placements))

    def to_cell_genome(self, config: ChallengeConfig) -> Genome:
        allowed = allowed_offsets(config)
        cells: set[tuple[int, int]] = set()
        for placement in self.placements:
            cells.update(placement.cells() & allowed)
        return Genome(frozenset(cells))

    def mutate(
        self,
        config: ChallengeConfig,
        rng: random.Random,
        add_rate: float,
        remove_rate: float,
        move_rate: float,
        change_rate: float,
        max_motifs: int,
    ) -> "MotifGenome":
        placements = list(self.placements)

        placements = [
            placement
            for placement in placements
            if len(placements) <= 1 or rng.random() >= remove_rate
        ]

        for index, placement in enumerate(placements):
            if rng.random() < move_rate:
                placements[index] = move_placement(config, placement, rng)
            if rng.random() < change_rate:
                placements[index] = MotifPlacement(
                    rng.choice(tuple(MOTIFS)),
                    placements[index].x,
                    placements[index].y,
                )

        if len(placements) < max_motifs and rng.random() < add_rate:
            placements.append(random_placement(config, rng))

        return MotifGenome(tuple(placements[:max_motifs]))

    def crossover(self, other: "MotifGenome", rng: random.Random, max_motifs: int) -> "MotifGenome":
        pool = list(self.placements) + list(other.placements)
        rng.shuffle(pool)
        count = min(max_motifs, max(1, rng.randint(1, len(pool))))
        return MotifGenome(tuple(pool[:count]))

    def to_dict(self) -> dict[str, list[dict[str, int | str]]]:
        return {"placements": [placement.to_dict() for placement in self.placements]}

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "MotifGenome":
        placements = payload.get("placements", [])
        if not isinstance(placements, list):
            raise ValueError("motif genome placements must be a list")
        return cls(tuple(MotifPlacement.from_dict(item) for item in placements))


def random_placement(config: ChallengeConfig, rng: random.Random) -> MotifPlacement:
    name = rng.choice(tuple(MOTIFS))
    motif = MOTIFS[name]
    width = max(x for x, _ in motif) + 1
    height = max(y for _, y in motif) + 1
    for _ in range(200):
        x = rng.randrange(0, max(1, config.entity_diameter - width + 1))
        y = rng.randrange(0, max(1, config.entity_diameter - height + 1))
        placement = MotifPlacement(name, x, y)
        if placement.cells() <= allowed_offsets(config):
            return placement
    return MotifPlacement("block", 0, 0)


def move_placement(
    config: ChallengeConfig,
    placement: MotifPlacement,
    rng: random.Random,
) -> MotifPlacement:
    for _ in range(50):
        moved = MotifPlacement(
            placement.name,
            max(0, min(config.entity_diameter - 1, placement.x + rng.randint(-4, 4))),
            max(0, min(config.entity_diameter - 1, placement.y + rng.randint(-4, 4))),
        )
        if moved.cells() <= allowed_offsets(config):
            return moved
    return random_placement(config, rng)


def allowed_offsets(config: ChallengeConfig) -> frozenset[tuple[int, int]]:
    protected = protected_local_offsets(config)
    return frozenset(
        offset
        for offset in circular_offsets(config.entity_diameter)
        if offset not in protected
    )


def protected_local_offsets(config: ChallengeConfig) -> set[tuple[int, int]]:
    entity_left = (config.arena_width - config.entity_diameter) // 2
    entity_top = (config.arena_height - config.entity_diameter) // 2
    protected: set[tuple[int, int]] = set()
    for core_x, core_y in stable_core(config):
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                protected.add((core_x + dx - entity_left, core_y + dy - entity_top))
    return protected

