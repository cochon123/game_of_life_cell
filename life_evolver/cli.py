from __future__ import annotations

import argparse
from pathlib import Path

from .evolution import EvolutionConfig, evolve, load_genome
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

    eval_parser = subparsers.add_parser("evaluate", help="evaluate a saved genome")
    eval_parser.add_argument("genome", type=Path)
    eval_parser.add_argument("--iterations", type=int, default=1000)
    eval_parser.add_argument("--glider-period", type=int, default=35)
    eval_parser.add_argument("--entity-diameter", type=int, default=50)
    eval_parser.add_argument("--arena-width", type=int, default=180)
    eval_parser.add_argument("--arena-height", type=int, default=120)
    eval_parser.add_argument("--max-live-cells", type=int, default=5000)
    eval_parser.add_argument("--max-outside-ratio", type=float, default=0.10)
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
    record_parser.add_argument("--fps", type=int, default=30)
    record_parser.add_argument("--scale", type=int, default=5)
    record_parser.add_argument("--keep-frames", action="store_true")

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

    raise ValueError(f"Unknown command: {args.command}")
