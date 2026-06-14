from __future__ import annotations

import argparse
from pathlib import Path

from .curriculum import CurriculumConfig, run_curriculum
from .evolution import EvolutionConfig, evolve, load_genome
from .motif_evolution import MotifEvolutionConfig, evolve_motifs
from .oscillator import (
    SearchConfig,
    analyze_pattern,
    load_pattern,
    record_pattern,
    save_pattern_json,
    save_rle,
    search_oscillators,
)
from .period_solver import PeriodSolveConfig, solve_period
from .qd_evolution import QDEvolutionConfig, evolve_qd
from .recording import record_video
from .simulation import ChallengeConfig, evaluate_genome


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="life_evolver",
        description="Evolve Conway Life entities that resist periodic glider attacks.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    evolve_parser = subparsers.add_parser("evolve", help="run the genetic search")
    evolve_parser.add_argument("--generations", type=int, default=40)
    evolve_parser.add_argument("--population", type=int, default=48)
    evolve_parser.add_argument("--iterations", type=int, default=1000)
    evolve_parser.add_argument("--seed", type=int, default=7)
    evolve_parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    evolve_parser.add_argument("--mutation-rate", type=float, default=0.015)
    evolve_parser.add_argument("--initial-density", type=float, default=0.22)
    evolve_parser.add_argument("--elite-count", type=int, default=4)
    evolve_parser.add_argument("--glider-period", type=int, default=35)
    evolve_parser.add_argument("--entity-diameter", type=int, default=50)
    evolve_parser.add_argument("--arena-width", type=int, default=180)
    evolve_parser.add_argument("--arena-height", type=int, default=120)
    evolve_parser.add_argument("--max-live-cells", type=int, default=5000)
    evolve_parser.add_argument("--max-outside-ratio", type=float, default=0.10)
    evolve_parser.add_argument("--lineage-scoring", action="store_true")
    evolve_parser.add_argument("--random-attack", action="store_true")
    evolve_parser.add_argument("--attack-seed", type=int, default=0)
    evolve_parser.add_argument("--min-entity-cells", type=int, default=0)

    motif_parser = subparsers.add_parser(
        "evolve-motifs",
        help="run MAP-Elites search over placed Life motifs",
    )
    motif_parser.add_argument("--generations", type=int, default=200)
    motif_parser.add_argument("--population", type=int, default=128)
    motif_parser.add_argument("--iterations", type=int, default=1000)
    motif_parser.add_argument("--seed", type=int, default=19)
    motif_parser.add_argument("--output-dir", type=Path, default=Path("artifacts/motif-qd"))
    motif_parser.add_argument("--glider-period", type=int, default=35)
    motif_parser.add_argument("--entity-diameter", type=int, default=50)
    motif_parser.add_argument("--arena-width", type=int, default=180)
    motif_parser.add_argument("--arena-height", type=int, default=120)
    motif_parser.add_argument("--max-live-cells", type=int, default=5000)
    motif_parser.add_argument("--max-outside-ratio", type=float, default=0.10)
    motif_parser.add_argument("--lineage-scoring", action="store_true")
    motif_parser.add_argument("--random-attack", action="store_true")
    motif_parser.add_argument("--attack-seed", type=int, default=0)
    motif_parser.add_argument("--min-entity-cells", type=int, default=0)
    motif_parser.add_argument("--min-motifs", type=int, default=18)
    motif_parser.add_argument("--max-motifs", type=int, default=140)
    motif_parser.add_argument("--add-rate", type=float, default=0.35)
    motif_parser.add_argument("--remove-rate", type=float, default=0.08)
    motif_parser.add_argument("--move-rate", type=float, default=0.35)
    motif_parser.add_argument("--change-rate", type=float, default=0.08)
    motif_parser.add_argument("--random-injection", type=float, default=0.12)

    qd_parser = subparsers.add_parser(
        "evolve-qd",
        help="run MAP-Elites search over raw cell genomes",
    )
    qd_parser.add_argument("--generations", type=int, default=300)
    qd_parser.add_argument("--population", type=int, default=128)
    qd_parser.add_argument("--iterations", type=int, default=1000)
    qd_parser.add_argument("--seed", type=int, default=29)
    qd_parser.add_argument("--output-dir", type=Path, default=Path("artifacts/cell-qd"))
    qd_parser.add_argument("--glider-period", type=int, default=35)
    qd_parser.add_argument("--entity-diameter", type=int, default=50)
    qd_parser.add_argument("--arena-width", type=int, default=180)
    qd_parser.add_argument("--arena-height", type=int, default=120)
    qd_parser.add_argument("--max-live-cells", type=int, default=5000)
    qd_parser.add_argument("--max-outside-ratio", type=float, default=0.10)
    qd_parser.add_argument("--lineage-scoring", action="store_true")
    qd_parser.add_argument("--random-attack", action="store_true")
    qd_parser.add_argument("--attack-seed", type=int, default=0)
    qd_parser.add_argument("--min-entity-cells", type=int, default=0)
    qd_parser.add_argument("--initial-density", type=float, default=0.04)
    qd_parser.add_argument("--base-mutation-rate", type=float, default=0.004)
    qd_parser.add_argument("--random-injection", type=float, default=0.08)
    qd_parser.add_argument("--seed-genome", type=Path)

    curriculum_parser = subparsers.add_parser(
        "evolve-curriculum",
        help="run staged QD training from no shooter to target shooter",
    )
    curriculum_parser.add_argument("--output-dir", type=Path, default=Path("artifacts/curriculum"))
    curriculum_parser.add_argument("--seed", type=int, default=101)
    curriculum_parser.add_argument("--population", type=int, default=128)
    curriculum_parser.add_argument("--stage-generations", type=int, default=80)
    curriculum_parser.add_argument("--final-generations", type=int, default=200)
    curriculum_parser.add_argument("--iterations", type=int, default=1000)
    curriculum_parser.add_argument("--entity-diameter", type=int, default=50)
    curriculum_parser.add_argument("--arena-width", type=int, default=180)
    curriculum_parser.add_argument("--arena-height", type=int, default=120)
    curriculum_parser.add_argument("--max-live-cells", type=int, default=1500)
    curriculum_parser.add_argument("--max-outside-ratio", type=float, default=0.10)
    curriculum_parser.add_argument("--initial-density", type=float, default=0.04)
    curriculum_parser.add_argument("--base-mutation-rate", type=float, default=0.003)
    curriculum_parser.add_argument("--random-injection", type=float, default=0.08)
    curriculum_parser.add_argument("--lineage-scoring", action="store_true")
    curriculum_parser.add_argument("--random-attack", action="store_true")
    curriculum_parser.add_argument("--attack-seed", type=int, default=0)
    curriculum_parser.add_argument("--min-entity-cells", type=int, default=0)
    curriculum_parser.add_argument("--seed-genome", type=Path)

    eval_parser = subparsers.add_parser("evaluate", help="evaluate a saved genome")
    eval_parser.add_argument("genome", type=Path)
    eval_parser.add_argument("--iterations", type=int, default=1000)
    eval_parser.add_argument("--glider-period", type=int, default=35)
    eval_parser.add_argument("--entity-diameter", type=int, default=50)
    eval_parser.add_argument("--arena-width", type=int, default=180)
    eval_parser.add_argument("--arena-height", type=int, default=120)
    eval_parser.add_argument("--max-live-cells", type=int, default=5000)
    eval_parser.add_argument("--max-outside-ratio", type=float, default=0.10)
    eval_parser.add_argument("--lineage-scoring", action="store_true")
    eval_parser.add_argument("--random-attack", action="store_true")
    eval_parser.add_argument("--attack-seed", type=int, default=0)
    eval_parser.add_argument("--min-entity-cells", type=int, default=0)
    eval_parser.add_argument("--render-every", type=int, default=0)

    record_parser = subparsers.add_parser("record", help="record a saved genome to MP4")
    record_parser.add_argument("genome", type=Path)
    record_parser.add_argument("--output", type=Path, default=Path("artifacts/resistance.mp4"))
    record_parser.add_argument("--iterations", type=int, default=1000)
    record_parser.add_argument("--glider-period", type=int, default=35)
    record_parser.add_argument("--entity-diameter", type=int, default=50)
    record_parser.add_argument("--arena-width", type=int, default=180)
    record_parser.add_argument("--arena-height", type=int, default=120)
    record_parser.add_argument("--max-live-cells", type=int, default=5000)
    record_parser.add_argument("--max-outside-ratio", type=float, default=0.10)
    record_parser.add_argument("--lineage-scoring", action="store_true")
    record_parser.add_argument("--random-attack", action="store_true")
    record_parser.add_argument("--attack-seed", type=int, default=0)
    record_parser.add_argument("--min-entity-cells", type=int, default=0)
    record_parser.add_argument("--fps", type=int, default=30)
    record_parser.add_argument("--scale", type=int, default=5)
    record_parser.add_argument("--keep-frames", action="store_true")

    oscillator_parser = subparsers.add_parser(
        "search-oscillators",
        help="search finite Life patterns that repeat as oscillators or spaceships",
    )
    oscillator_parser.add_argument("--attempts", type=int, default=2000)
    oscillator_parser.add_argument("--max-steps", type=int, default=200)
    oscillator_parser.add_argument("--seed", type=int, default=1)
    oscillator_parser.add_argument("--output-dir", type=Path, default=Path("artifacts/oscillators"))
    oscillator_parser.add_argument("--width", type=int, default=12)
    oscillator_parser.add_argument("--height", type=int, default=12)
    oscillator_parser.add_argument("--density", type=float, default=0.25)
    oscillator_parser.add_argument("--mutation-rate", type=float, default=0.08)
    oscillator_parser.add_argument("--seed-pattern", type=Path)
    oscillator_parser.add_argument("--keep-still-lifes", action="store_true")
    oscillator_parser.add_argument("--min-period", type=int, default=2)
    oscillator_parser.add_argument("--min-population", type=int, default=1)
    oscillator_parser.add_argument("--connected-only", action="store_true")
    oscillator_parser.add_argument("--reject-known-small", action="store_true")

    analyze_parser = subparsers.add_parser("analyze-pattern", help="analyze a saved pattern")
    analyze_parser.add_argument("pattern", type=Path)
    analyze_parser.add_argument("--max-steps", type=int, default=200)
    analyze_parser.add_argument("--save-rle", type=Path)
    analyze_parser.add_argument("--save-json", type=Path)

    pattern_record_parser = subparsers.add_parser(
        "record-pattern",
        help="record a saved finite pattern to MP4",
    )
    pattern_record_parser.add_argument("pattern", type=Path)
    pattern_record_parser.add_argument("--output", type=Path, default=Path("artifacts/pattern.mp4"))
    pattern_record_parser.add_argument("--steps", type=int, default=100)
    pattern_record_parser.add_argument("--fps", type=int, default=12)
    pattern_record_parser.add_argument("--scale", type=int, default=14)

    solve_parser = subparsers.add_parser(
        "solve-period",
        help="use Z3 constraints to solve for exact-period Life oscillators",
    )
    solve_parser.add_argument("--width", type=int, default=8)
    solve_parser.add_argument("--height", type=int, default=8)
    solve_parser.add_argument("--period", type=int, default=3)
    solve_parser.add_argument("--min-population", type=int, default=7)
    solve_parser.add_argument("--max-population", type=int, default=80)
    solve_parser.add_argument("--max-solutions", type=int, default=3)
    solve_parser.add_argument("--output-dir", type=Path, default=Path("artifacts/period-solver"))
    solve_parser.add_argument("--allow-disconnected", action="store_true")
    solve_parser.add_argument("--allow-known-small", action="store_true")
    solve_parser.add_argument("--timeout-ms", type=int, default=60_000)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "evolve":
        challenge = ChallengeConfig(
            iterations=args.iterations,
            glider_period=args.glider_period,
            entity_diameter=args.entity_diameter,
            arena_width=args.arena_width,
            arena_height=args.arena_height,
            max_live_cells=args.max_live_cells,
            max_outside_ratio=args.max_outside_ratio,
            lineage_scoring=args.lineage_scoring,
            random_attack=args.random_attack,
            attack_seed=args.attack_seed,
            min_entity_cells=args.min_entity_cells,
        )
        config = EvolutionConfig(
            generations=args.generations,
            population_size=args.population,
            seed=args.seed,
            output_dir=args.output_dir,
            mutation_rate=args.mutation_rate,
            initial_density=args.initial_density,
            elite_count=args.elite_count,
            challenge=challenge,
        )
        evolve(config)
        return

    if args.command == "evolve-motifs":
        challenge = ChallengeConfig(
            iterations=args.iterations,
            glider_period=args.glider_period,
            entity_diameter=args.entity_diameter,
            arena_width=args.arena_width,
            arena_height=args.arena_height,
            max_live_cells=args.max_live_cells,
            max_outside_ratio=args.max_outside_ratio,
            lineage_scoring=args.lineage_scoring,
            random_attack=args.random_attack,
            attack_seed=args.attack_seed,
            min_entity_cells=args.min_entity_cells,
        )
        config = MotifEvolutionConfig(
            generations=args.generations,
            population_size=args.population,
            seed=args.seed,
            output_dir=args.output_dir,
            challenge=challenge,
            min_motifs=args.min_motifs,
            max_motifs=args.max_motifs,
            add_rate=args.add_rate,
            remove_rate=args.remove_rate,
            move_rate=args.move_rate,
            change_rate=args.change_rate,
            random_injection=args.random_injection,
        )
        evolve_motifs(config)
        return

    if args.command == "evolve-qd":
        challenge = ChallengeConfig(
            iterations=args.iterations,
            glider_period=args.glider_period,
            entity_diameter=args.entity_diameter,
            arena_width=args.arena_width,
            arena_height=args.arena_height,
            max_live_cells=args.max_live_cells,
            max_outside_ratio=args.max_outside_ratio,
            lineage_scoring=args.lineage_scoring,
            random_attack=args.random_attack,
            attack_seed=args.attack_seed,
            min_entity_cells=args.min_entity_cells,
        )
        config = QDEvolutionConfig(
            generations=args.generations,
            population_size=args.population,
            seed=args.seed,
            output_dir=args.output_dir,
            challenge=challenge,
            initial_density=args.initial_density,
            base_mutation_rate=args.base_mutation_rate,
            random_injection=args.random_injection,
            seed_genome=load_genome(args.seed_genome) if args.seed_genome else None,
        )
        evolve_qd(config)
        return

    if args.command == "evolve-curriculum":
        config = CurriculumConfig(
            output_dir=args.output_dir,
            seed=args.seed,
            population_size=args.population,
            stage_generations=args.stage_generations,
            final_generations=args.final_generations,
            iterations=args.iterations,
            arena_width=args.arena_width,
            arena_height=args.arena_height,
            entity_diameter=args.entity_diameter,
            max_live_cells=args.max_live_cells,
            max_outside_ratio=args.max_outside_ratio,
            initial_density=args.initial_density,
            base_mutation_rate=args.base_mutation_rate,
            random_injection=args.random_injection,
            lineage_scoring=args.lineage_scoring,
            random_attack=args.random_attack,
            attack_seed=args.attack_seed,
            min_entity_cells=args.min_entity_cells,
            seed_genome=load_genome(args.seed_genome) if args.seed_genome else None,
        )
        run_curriculum(config)
        return

    if args.command == "evaluate":
        genome = load_genome(args.genome)
        challenge = ChallengeConfig(
            iterations=args.iterations,
            glider_period=args.glider_period,
            entity_diameter=args.entity_diameter,
            arena_width=args.arena_width,
            arena_height=args.arena_height,
            render_every=args.render_every,
            max_live_cells=args.max_live_cells,
            max_outside_ratio=args.max_outside_ratio,
            lineage_scoring=args.lineage_scoring,
            random_attack=args.random_attack,
            attack_seed=args.attack_seed,
            min_entity_cells=args.min_entity_cells,
        )
        result = evaluate_genome(genome, challenge)
        print(result.summary())
        return

    if args.command == "record":
        genome = load_genome(args.genome)
        challenge = ChallengeConfig(
            iterations=args.iterations,
            glider_period=args.glider_period,
            entity_diameter=args.entity_diameter,
            arena_width=args.arena_width,
            arena_height=args.arena_height,
            max_live_cells=args.max_live_cells,
            max_outside_ratio=args.max_outside_ratio,
            lineage_scoring=args.lineage_scoring,
            random_attack=args.random_attack,
            attack_seed=args.attack_seed,
            min_entity_cells=args.min_entity_cells,
        )
        output = record_video(
            genome,
            challenge,
            args.output,
            fps=args.fps,
            scale=args.scale,
            keep_frames=args.keep_frames,
        )
        print(f"video saved to {output}")
        return

    if args.command == "search-oscillators":
        seed_pattern = load_pattern(args.seed_pattern) if args.seed_pattern else None
        config = SearchConfig(
            attempts=args.attempts,
            max_steps=args.max_steps,
            seed=args.seed,
            output_dir=args.output_dir,
            width=args.width,
            height=args.height,
            density=args.density,
            mutation_rate=args.mutation_rate,
            seed_pattern=seed_pattern,
            keep_still_lifes=args.keep_still_lifes,
            min_period=args.min_period,
            min_population=args.min_population,
            connected_only=args.connected_only,
            reject_known_small=args.reject_known_small,
        )
        discoveries = search_oscillators(config)
        print(f"discoveries={len(discoveries)} summary={args.output_dir / 'summary.json'}")
        return

    if args.command == "analyze-pattern":
        pattern = load_pattern(args.pattern)
        result = analyze_pattern(pattern, args.max_steps)
        print(result.to_dict())
        if args.save_rle:
            save_rle(args.save_rle, pattern, args.pattern.stem)
        if args.save_json:
            save_pattern_json(args.save_json, pattern, result)
        return

    if args.command == "record-pattern":
        pattern = load_pattern(args.pattern)
        output = record_pattern(
            pattern,
            args.output,
            steps=args.steps,
            fps=args.fps,
            scale=args.scale,
        )
        print(f"video saved to {output}")
        return

    if args.command == "solve-period":
        config = PeriodSolveConfig(
            width=args.width,
            height=args.height,
            period=args.period,
            min_population=args.min_population,
            max_population=args.max_population,
            max_solutions=args.max_solutions,
            output_dir=args.output_dir,
            connected_only=not args.allow_disconnected,
            reject_known_small=not args.allow_known_small,
            timeout_ms=args.timeout_ms,
        )
        solve_period(config)
        return

    raise ValueError(f"Unknown command: {args.command}")
