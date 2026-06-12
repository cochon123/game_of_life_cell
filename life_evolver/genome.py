from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Genome:
    cells: frozenset[tuple[int, int]]

    @classmethod
    def random(
        cls,
        offsets: tuple[tuple[int, int], ...],
        density: float,
        rng: random.Random,
    ) -> "Genome":
        return cls(frozenset(cell for cell in offsets if rng.random() < density))

    def crossover(self, other: "Genome", rng: random.Random) -> "Genome":
        pool = self.cells | other.cells
        child = {
            cell
            for cell in pool
            if (cell in self.cells and cell in other.cells)
            or rng.choice((cell in self.cells, cell in other.cells))
        }
        return Genome(frozenset(child))

    def mutate(
        self,
        offsets: tuple[tuple[int, int], ...],
        mutation_rate: float,
        rng: random.Random,
    ) -> "Genome":
        cells = set(self.cells)
        for cell in offsets:
            if rng.random() < mutation_rate:
                if cell in cells:
                    cells.remove(cell)
                else:
                    cells.add(cell)
        return Genome(frozenset(cells))


def circular_offsets(diameter: int) -> tuple[tuple[int, int], ...]:
    if diameter <= 0:
        raise ValueError("diameter must be positive")

    radius = diameter / 2
    center = (diameter - 1) / 2
    offsets: list[tuple[int, int]] = []
    for y in range(diameter):
        for x in range(diameter):
            if (x - center) ** 2 + (y - center) ** 2 <= radius**2:
                offsets.append((x, y))
    return tuple(offsets)

