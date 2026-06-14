from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

from .evolution import EvolutionConfig, save_genome
from .genome import Genome
from .motifs import MotifGenome
from .simulation import ChallengeConfig, EvaluationResult, evaluate_genome


@dataclass(frozen=True)
class MotifEvolutionConfig:
    generations: int
    population_size: int
    seed: int
    output_dir: Path
    challenge: ChallengeConfig
    min_motifs: int = 18
    max_motifs: int = 140
    add_rate: float = 0.35
    remove_rate: float = 0.08
    move_rate: float = 0.35
    change_rate: float = 0.08
    random_injection: float = 0.12


@dataclass(frozen=True)
class ScoredMotif:
    result: EvaluationResult
    motif_genome: MotifGenome
    cell_genome: Genome


def evolve_motifs(config: MotifEvolutionConfig) -> MotifGenome:
    rng = random.Random(config.seed)
    archive: dict[tuple[int, str, int, int], ScoredMotif] = {}
    population = [
        MotifGenome.random(config.challenge, rng, config.min_motifs, config.max_motifs)
        for _ in range(config.population_size)
    ]

    config.output_dir.mkdir(parents=True, exist_ok=True)
    stats_path = config.output_dir / "motif_run.jsonl"
    best_path = config.output_dir / "best.json"
    motif_best_path = config.output_dir / "best_motif.json"

    best: ScoredMotif | None = None
    with stats_path.open("w", encoding="utf-8") as stats_file:
        for generation in range(config.generations):
            scored_generation: list[ScoredMotif] = []
            for motif_genome in population:
                cell_genome = motif_genome.to_cell_genome(config.challenge)
                result = evaluate_genome(cell_genome, config.challenge)
                scored = ScoredMotif(result, motif_genome, cell_genome)
                scored_generation.append(scored)
                _insert_archive(archive, scored)
                if best is None or quality_key(scored.result) > quality_key(best.result):
                    best = scored
                    _save_best(best_path, motif_best_path, best, config)

            generation_best = max(scored_generation, key=lambda item: quality_key(item.result))
            archive_best = max(archive.values(), key=lambda item: quality_key(item.result))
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

            population = _next_population(archive, config, rng)

    assert best is not None
    print(f"best saved to {best_path}")
    print(best.result.summary())
    return best.motif_genome


def quality_key(result: EvaluationResult) -> tuple[int, int, float, int, float]:
    return (
        result.survived_iterations,
        0 if result.failed else 1,
        -result.outside_ratio,
        result.final_entity_cells,
        result.fitness,
    )


def behavior_key(result: EvaluationResult) -> tuple[int, str, int, int]:
    survival_bucket = min(100, result.survived_iterations // 10)
    outside_bucket = min(20, int(result.outside_ratio * 100))
    density_bucket = min(20, result.final_entity_cells // 25)
    return (
        survival_bucket,
        result.failure_reason or "none",
        outside_bucket,
        density_bucket,
    )


def _insert_archive(
    archive: dict[tuple[int, str, int, int], ScoredMotif],
    scored: ScoredMotif,
) -> None:
    key = behavior_key(scored.result)
    current = archive.get(key)
    if current is None or quality_key(scored.result) > quality_key(current.result):
        archive[key] = scored


def _next_population(
    archive: dict[tuple[int, str, int, int], ScoredMotif],
    config: MotifEvolutionConfig,
    rng: random.Random,
) -> list[MotifGenome]:
    elites = list(archive.values())
    population: list[MotifGenome] = []
    while len(population) < config.population_size:
        if not elites or rng.random() < config.random_injection:
            population.append(
                MotifGenome.random(
                    config.challenge,
                    rng,
                    config.min_motifs,
                    config.max_motifs,
                )
            )
            continue

        parent_a = _pick_parent(elites, rng).motif_genome
        if len(elites) > 1 and rng.random() < 0.35:
            parent_b = _pick_parent(elites, rng).motif_genome
            child = parent_a.crossover(parent_b, rng, config.max_motifs)
        else:
            child = parent_a

        population.append(
            child.mutate(
                config.challenge,
                rng,
                add_rate=config.add_rate,
                remove_rate=config.remove_rate,
                move_rate=config.move_rate,
                change_rate=config.change_rate,
                max_motifs=config.max_motifs,
            )
        )
    return population


def _pick_parent(elites: list[ScoredMotif], rng: random.Random) -> ScoredMotif:
    sample = rng.sample(elites, min(6, len(elites)))
    if rng.random() < 0.75:
        return max(sample, key=lambda item: quality_key(item.result))
    return rng.choice(elites)


def _save_best(
    best_path: Path,
    motif_best_path: Path,
    best: ScoredMotif,
    config: MotifEvolutionConfig,
) -> None:
    save_genome(
        best_path,
        best.cell_genome,
        best.result,
        EvolutionConfig(
            generations=config.generations,
            population_size=config.population_size,
            seed=config.seed,
            output_dir=config.output_dir,
            mutation_rate=0.0,
            initial_density=0.0,
            elite_count=0,
            challenge=config.challenge,
        ),
    )
    payload = {
        "format": "life-evolver-motif-genome-v1",
        "result": best.result.to_dict(),
        "motif_genome": best.motif_genome.to_dict(),
    }
    motif_best_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

