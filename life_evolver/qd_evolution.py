from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

from .evolution import EvolutionConfig, evolvable_offsets, save_genome
from .genome import Genome
from .motif_evolution import behavior_key, quality_key
from .simulation import ChallengeConfig, EvaluationResult, evaluate_genome


@dataclass(frozen=True)
class QDEvolutionConfig:
    generations: int
    population_size: int
    seed: int
    output_dir: Path
    challenge: ChallengeConfig
    initial_density: float = 0.04
    base_mutation_rate: float = 0.004
    random_injection: float = 0.08
    seed_genome: Genome | None = None


@dataclass(frozen=True)
class ScoredGenome:
    result: EvaluationResult
    genome: Genome


def evolve_qd(config: QDEvolutionConfig) -> Genome:
    rng = random.Random(config.seed)
    offsets = evolvable_offsets(config.challenge)
    population = [
        Genome.random(offsets, config.initial_density, rng)
        for _ in range(config.population_size)
    ]
    if config.seed_genome is not None:
        population[0] = config.seed_genome

    archive: dict[tuple[int, str, int, int], ScoredGenome] = {}
    best: ScoredGenome | None = None

    config.output_dir.mkdir(parents=True, exist_ok=True)
    stats_path = config.output_dir / "qd_run.jsonl"
    best_path = config.output_dir / "best.json"

    with stats_path.open("w", encoding="utf-8") as stats_file:
        for generation in range(config.generations):
            scored_generation: list[ScoredGenome] = []
            for genome in population:
                result = evaluate_genome(genome, config.challenge)
                scored = ScoredGenome(result, genome)
                scored_generation.append(scored)
                _insert_archive(archive, scored)
                if best is None or quality_key(result) > quality_key(best.result):
                    best = scored
                    _save_qd_best(best_path, best, config)

            archive_best = max(archive.values(), key=lambda item: quality_key(item.result))
            generation_best = max(scored_generation, key=lambda item: quality_key(item.result))
            record = {
                "generation": generation,
                "archive_size": len(archive),
                "generation_best": generation_best.result.to_dict(),
                "archive_best": archive_best.result.to_dict(),
                "mean_survived_iterations": sum(
                    item.result.survived_iterations for item in scored_generation
                )
                / len(scored_generation),
            }
            stats_file.write(json.dumps(record) + "\n")
            stats_file.flush()
            print(
                "generation={generation} archive={archive} survived={survived} "
                "failed={failed} reason={reason} outside={outside:.3f}".format(
                    generation=generation,
                    archive=len(archive),
                    survived=archive_best.result.survived_iterations,
                    failed=archive_best.result.failed,
                    reason=archive_best.result.failure_reason,
                    outside=archive_best.result.outside_ratio,
                )
            )

            population = _next_population(archive, offsets, config, rng)

    assert best is not None
    print(f"best saved to {best_path}")
    print(best.result.summary())
    return best.genome


def _insert_archive(
    archive: dict[tuple[int, str, int, int], ScoredGenome],
    scored: ScoredGenome,
) -> None:
    key = behavior_key(scored.result)
    current = archive.get(key)
    if current is None or quality_key(scored.result) > quality_key(current.result):
        archive[key] = scored


def _next_population(
    archive: dict[tuple[int, str, int, int], ScoredGenome],
    offsets: tuple[tuple[int, int], ...],
    config: QDEvolutionConfig,
    rng: random.Random,
) -> list[Genome]:
    elites = list(archive.values())
    population: list[Genome] = []
    while len(population) < config.population_size:
        if not elites or rng.random() < config.random_injection:
            population.append(Genome.random(offsets, config.initial_density, rng))
            continue

        parent = _pick_parent(elites, rng).genome
        if len(elites) > 1 and rng.random() < 0.25:
            parent = parent.crossover(_pick_parent(elites, rng).genome, rng)

        mutation_rate = config.base_mutation_rate * rng.choice((0.25, 0.5, 1.0, 2.0, 4.0))
        population.append(parent.mutate(offsets, mutation_rate, rng))

    return population


def _pick_parent(elites: list[ScoredGenome], rng: random.Random) -> ScoredGenome:
    sample = rng.sample(elites, min(8, len(elites)))
    if rng.random() < 0.85:
        return max(sample, key=lambda item: quality_key(item.result))
    return rng.choice(elites)


def _save_qd_best(path: Path, best: ScoredGenome, config: QDEvolutionConfig) -> None:
    save_genome(
        path,
        best.genome,
        best.result,
        EvolutionConfig(
            generations=config.generations,
            population_size=config.population_size,
            seed=config.seed,
            output_dir=config.output_dir,
            mutation_rate=config.base_mutation_rate,
            initial_density=config.initial_density,
            elite_count=0,
            challenge=config.challenge,
        ),
    )

