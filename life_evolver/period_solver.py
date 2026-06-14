from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .oscillator import (
    Pattern,
    analyze_pattern,
    connected_components,
    locally_novel,
    save_pattern_json,
)


@dataclass(frozen=True)
class PeriodSolveConfig:
    width: int
    height: int
    period: int
    min_population: int
    max_population: int
    max_solutions: int
    output_dir: Path
    connected_only: bool = True
    reject_known_small: bool = True
    timeout_ms: int = 60_000


def solve_period(config: PeriodSolveConfig) -> list[tuple[Pattern, dict[str, object]]]:
    try:
        import z3
    except ImportError as exc:  # pragma: no cover - depends on optional local venv.
        raise RuntimeError(
            "z3-solver is required. Use .venv/bin/python after installing z3-solver."
        ) from exc

    config.output_dir.mkdir(parents=True, exist_ok=True)
    solver = z3.Solver()
    solver.set(timeout=config.timeout_ms)

    cells = [
        [
            [
                z3.Bool(f"c_{t}_{x}_{y}")
                for y in range(config.height)
            ]
            for x in range(config.width)
        ]
        for t in range(config.period)
    ]

    for t in range(config.period):
        next_t = (t + 1) % config.period
        for x in range(config.width):
            for y in range(config.height):
                live_neighbors = _neighbor_sum(z3, cells[t], x, y, config.width, config.height)
                current = cells[t][x][y]
                next_cell = cells[next_t][x][y]
                solver.add(
                    next_cell
                    == z3.Or(
                        live_neighbors == 3,
                        z3.And(current, live_neighbors == 2),
                    )
                )

    population = z3.Sum(
        [z3.If(cells[0][x][y], 1, 0) for x in range(config.width) for y in range(config.height)]
    )
    solver.add(population >= config.min_population)
    solver.add(population <= config.max_population)

    for divisor in _proper_divisors(config.period):
        solver.add(
            z3.Or(
                [
                    cells[0][x][y] != cells[divisor][x][y]
                    for x in range(config.width)
                    for y in range(config.height)
                ]
            )
        )

    accepted: list[tuple[Pattern, dict[str, object]]] = []
    attempted = 0
    while len(accepted) < config.max_solutions and solver.check() == z3.sat:
        attempted += 1
        model = solver.model()
        pattern = frozenset(
            (x, y)
            for x in range(config.width)
            for y in range(config.height)
            if z3.is_true(model.evaluate(cells[0][x][y], model_completion=True))
        )
        solver.add(
            z3.Or(
                [
                    cells[0][x][y] != z3.BoolVal((x, y) in pattern)
                    for x in range(config.width)
                    for y in range(config.height)
                ]
            )
        )

        result = analyze_pattern(pattern, config.period * 4 + 4)
        if not result.found or not result.starts_repeating:
            continue
        if result.period != config.period:
            continue
        if config.connected_only and len(connected_components(pattern)) != 1:
            continue
        if config.reject_known_small and not locally_novel(pattern, result):
            continue

        payload = {
            "attempted_models": attempted,
            "result": result.to_dict(),
            "population": len(pattern),
        }
        accepted.append((pattern, payload))
        save_pattern_json(
            config.output_dir / f"period-{config.period}-solution-{len(accepted):03d}.json",
            pattern,
            result,
        )
        print(
            "accepted={count} attempted={attempted} period={period} population={population} "
            "score={score:.3f}".format(
                count=len(accepted),
                attempted=attempted,
                period=result.period,
                population=len(pattern),
                score=result.score(),
            )
        )

    summary = [
        {"index": index + 1, "cells": [[x, y] for x, y in sorted(pattern)], **payload}
        for index, (pattern, payload) in enumerate(accepted)
    ]
    (config.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"accepted={len(accepted)} summary={config.output_dir / 'summary.json'}")
    return accepted


def _neighbor_sum(z3, phase, x: int, y: int, width: int, height: int):
    terms = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            nx = x + dx
            ny = y + dy
            if 0 <= nx < width and 0 <= ny < height:
                terms.append(z3.If(phase[nx][ny], 1, 0))
    if not terms:
        return 0
    return z3.Sum(terms)


def _proper_divisors(value: int) -> list[int]:
    return [candidate for candidate in range(1, value) if value % candidate == 0]

