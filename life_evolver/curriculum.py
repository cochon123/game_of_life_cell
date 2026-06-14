from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .genome import Genome
from .qd_evolution import QDEvolutionConfig, evolve_qd
from .simulation import ChallengeConfig, evaluate_genome


@dataclass(frozen=True)
class CurriculumConfig:
    output_dir: Path
    seed: int
    population_size: int
    stage_generations: int
    final_generations: int
    iterations: int
    arena_width: int
    arena_height: int
    entity_diameter: int
    max_live_cells: int
    max_outside_ratio: float
    initial_density: float
    base_mutation_rate: float
    random_injection: float
    lineage_scoring: bool
    random_attack: bool
    attack_seed: int
    min_entity_cells: int
    seed_genome: Genome | None = None


def run_curriculum(config: CurriculumConfig) -> Genome:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    stages = [
        ("no-shooter", 0, config.stage_generations),
        ("slow-shooter", 100, config.stage_generations),
        ("medium-shooter", 60, config.stage_generations),
        ("target-shooter", 35, config.final_generations),
    ]

    current = config.seed_genome
    records = []
    for index, (name, glider_period, generations) in enumerate(stages):
        stage_dir = config.output_dir / f"{index:02d}-{name}"
        challenge = ChallengeConfig(
            iterations=config.iterations,
            arena_width=config.arena_width,
            arena_height=config.arena_height,
            entity_diameter=config.entity_diameter,
            glider_period=glider_period,
            max_live_cells=config.max_live_cells,
            max_outside_ratio=config.max_outside_ratio,
            lineage_scoring=config.lineage_scoring,
            random_attack=config.random_attack,
            attack_seed=config.attack_seed + index,
            min_entity_cells=config.min_entity_cells,
        )
        stage_config = QDEvolutionConfig(
            generations=generations,
            population_size=config.population_size,
            seed=config.seed + index,
            output_dir=stage_dir,
            challenge=challenge,
            initial_density=config.initial_density,
            base_mutation_rate=config.base_mutation_rate,
            random_injection=config.random_injection,
            seed_genome=current,
        )
        current = evolve_qd(stage_config)
        result = evaluate_genome(current, challenge)
        records.append(
            {
                "stage": name,
                "glider_period": glider_period,
                "generations": generations,
                "result": result.to_dict(),
                "best_path": str(stage_dir / "best.json"),
            }
        )

    summary_path = config.output_dir / "curriculum_summary.json"
    summary_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"curriculum summary saved to {summary_path}")
    return current
