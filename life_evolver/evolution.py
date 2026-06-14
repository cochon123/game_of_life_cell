from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

from .genome import Genome, circular_offsets
from .simulation import ChallengeConfig, EvaluationResult, evaluate_genome, stable_core


@dataclass(frozen=True)
class EvolutionConfig:
    generations: int
    population_size: int
    seed: int
    output_dir: Path
    mutation_rate: float
    initial_density: float
    elite_count: int
    challenge: ChallengeConfig


def evolve(config: EvolutionConfig) -> Genome:
    rng = random.Random(config.seed)
    offsets = evolvable_offsets(config.challenge)
    population = [
        Genome.random(offsets, config.initial_density, rng)
        for _ in range(config.population_size)
    ]

    config.output_dir.mkdir(parents=True, exist_ok=True)
    stats_path = config.output_dir / "run.jsonl"
    best_path = config.output_dir / "best.json"

    best_genome = population[0]
    best_result: EvaluationResult | None = None

    with stats_path.open("w", encoding="utf-8") as stats_file:
        for generation in range(config.generations):
            scored = [(evaluate_genome(genome, config.challenge), genome) for genome in population]
            scored.sort(key=lambda pair: pair[0].fitness, reverse=True)

            generation_best, generation_best_genome = scored[0]
            if best_result is None or generation_best.fitness > best_result.fitness:
                best_result = generation_best
                best_genome = generation_best_genome
                save_genome(best_path, best_genome, best_result, config)

            record = {
                "generation": generation,
                "best_fitness": generation_best.fitness,
                "best_survived_iterations": generation_best.survived_iterations,
                "best_final_entity_cells": generation_best.final_entity_cells,
                "best_failed": generation_best.failed,
                "best_failure_reason": generation_best.failure_reason,
                "best_outside_ratio": generation_best.outside_ratio,
                "mean_fitness": sum(result.fitness for result, _ in scored) / len(scored),
            }
            stats_file.write(json.dumps(record) + "\n")
            stats_file.flush()
            print(
                "generation={generation} fitness={fitness:.2f} survived={survived} "
                "final_cells={cells} failed={failed} reason={reason}".format(
                    generation=generation,
                    fitness=generation_best.fitness,
                    survived=generation_best.survived_iterations,
                    cells=generation_best.final_entity_cells,
                    failed=generation_best.failed,
                    reason=generation_best.failure_reason,
                )
            )

            population = _next_generation(scored, config, rng, offsets)

    assert best_result is not None
    print(f"best saved to {best_path}")
    print(best_result.summary())
    return best_genome


def evolvable_offsets(config: ChallengeConfig) -> tuple[tuple[int, int], ...]:
    protected = _protected_local_offsets(config)
    return tuple(
        offset
        for offset in circular_offsets(config.entity_diameter)
        if offset not in protected
    )


def _protected_local_offsets(config: ChallengeConfig) -> set[tuple[int, int]]:
    entity_left = (config.arena_width - config.entity_diameter) // 2
    entity_top = (config.arena_height - config.entity_diameter) // 2
    protected: set[tuple[int, int]] = set()
    for core_x, core_y in stable_core(config):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                protected.add((core_x + dx - entity_left, core_y + dy - entity_top))
    return protected


def _next_generation(
    scored: list[tuple[EvaluationResult, Genome]],
    config: EvolutionConfig,
    rng: random.Random,
    offsets: tuple[tuple[int, int], ...],
) -> list[Genome]:
    elite_count = min(config.elite_count, len(scored))
    next_population = [genome for _, genome in scored[:elite_count]]

    while len(next_population) < config.population_size:
        parent_a = _tournament(scored, rng)
        parent_b = _tournament(scored, rng)
        child = parent_a.crossover(parent_b, rng)
        child = child.mutate(offsets, config.mutation_rate, rng)
        next_population.append(child)

    return next_population


def _tournament(scored: list[tuple[EvaluationResult, Genome]], rng: random.Random) -> Genome:
    sample_size = min(4, len(scored))
    candidates = rng.sample(scored, sample_size)
    candidates.sort(key=lambda pair: pair[0].fitness, reverse=True)
    return candidates[0][1]


def save_genome(
    path: Path,
    genome: Genome,
    result: EvaluationResult,
    config: EvolutionConfig,
) -> None:
    payload = {
        "format": "life-evolver-genome-v1",
        "challenge": {
            "iterations": config.challenge.iterations,
            "entity_diameter": config.challenge.entity_diameter,
            "glider_period": config.challenge.glider_period,
            "arena_width": config.challenge.arena_width,
            "arena_height": config.challenge.arena_height,
            "max_live_cells": config.challenge.max_live_cells,
            "max_outside_ratio": config.challenge.max_outside_ratio,
            "lineage_scoring": config.challenge.lineage_scoring,
            "random_attack": config.challenge.random_attack,
            "attack_seed": config.challenge.attack_seed,
            "min_entity_cells": config.challenge.min_entity_cells,
        },
        "result": result.to_dict(),
        "cells": sorted([list(cell) for cell in genome.cells]),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_genome(path: Path) -> Genome:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("format") != "life-evolver-genome-v1":
        raise ValueError(f"Unsupported genome format in {path}")
    return Genome(frozenset((int(x), int(y)) for x, y in payload["cells"]))
