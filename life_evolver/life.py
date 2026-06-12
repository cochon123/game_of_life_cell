from __future__ import annotations

from collections import Counter


Cell = tuple[int, int]


def step(live_cells: frozenset[Cell], width: int, height: int) -> frozenset[Cell]:
    neighbors: Counter[Cell] = Counter()
    for x, y in live_cells:
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx = x + dx
                ny = y + dy
                if 0 <= nx < width and 0 <= ny < height:
                    neighbors[(nx, ny)] += 1

    return frozenset(
        cell
        for cell, count in neighbors.items()
        if count == 3 or (count == 2 and cell in live_cells)
    )


def render(
    live_cells: frozenset[Cell],
    width: int,
    height: int,
    viewport: tuple[int, int, int, int] | None = None,
) -> str:
    left, top, right, bottom = viewport or (0, 0, width, height)
    lines = []
    for y in range(top, min(bottom, height)):
        line = []
        for x in range(left, min(right, width)):
            line.append("#" if (x, y) in live_cells else ".")
        lines.append("".join(line))
    return "\n".join(lines)

