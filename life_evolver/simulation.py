from __future__ import annotations

from dataclasses import dataclass

from .genome import Genome
from .life import Cell, render, step

try:
    from .compiled import (
        FAILURE_MAX_LIVE_CELLS_EXCEEDED,
        FAILURE_OUTSIDE_RATIO_EXCEEDED,
        FAILURE_STABLE_CORE_MODIFIED,
        FAILURE_BODY_TOO_SMALL,
        evaluate_compiled,
        evaluate_lineage_compiled,
    )
except ImportError:  # pragma: no cover - exercised only when optional deps are absent.
    evaluate_compiled = None
    evaluate_lineage_compiled = None
    FAILURE_MAX_LIVE_CELLS_EXCEEDED = 3
    FAILURE_OUTSIDE_RATIO_EXCEEDED = 2
    FAILURE_STABLE_CORE_MODIFIED = 1
    FAILURE_BODY_TOO_SMALL = 4


@dataclass(frozen=True)
class ChallengeConfig:
    iterations: int = 1000
    arena_width: int = 180
    arena_height: int = 120
    entity_diameter: int = 50
    glider_period: int = 35
    render_every: int = 0
    max_live_cells: int = 5000
    max_outside_ratio: float = 0.10
    lineage_scoring: bool = False
    random_attack: bool = False
    attack_seed: int = 0
    min_entity_cells: int = 0


@dataclass(frozen=True)
class EvaluationResult:
    fitness: float
    survived_iterations: int
    final_entity_cells: int
    max_entity_cells: int
    escaped_cells: int
    total_live_cells: int
    failed: bool
    failure_reason: str
    outside_ratio: float

    def summary(self) -> str:
        return (
            f"fitness={self.fitness:.2f} "
            f"survived_iterations={self.survived_iterations} "
            f"final_entity_cells={self.final_entity_cells} "
            f"max_entity_cells={self.max_entity_cells} "
            f"escaped_cells={self.escaped_cells} "
            f"total_live_cells={self.total_live_cells} "
            f"outside_ratio={self.outside_ratio:.3f} "
            f"failed={self.failed} "
            f"failure_reason={self.failure_reason}"
        )

    def to_dict(self) -> dict[str, int | float | bool | str]:
        return {
            "fitness": self.fitness,
            "survived_iterations": self.survived_iterations,
            "final_entity_cells": self.final_entity_cells,
            "max_entity_cells": self.max_entity_cells,
            "escaped_cells": self.escaped_cells,
            "total_live_cells": self.total_live_cells,
            "failed": self.failed,
            "failure_reason": self.failure_reason,
            "outside_ratio": self.outside_ratio,
        }


def evaluate_genome(genome: Genome, config: ChallengeConfig) -> EvaluationResult:
    if config.render_every == 0 and evaluate_compiled is not None:
        return _evaluate_genome_compiled(genome, config)

    entity_left, entity_top = entity_origin(config)
    entity_zone = entity_square(config)
    protected_core = stable_core(config)
    live_cells = initial_live_cells(genome, config)

    max_entity_cells = len(live_cells & entity_zone)
    survived_iterations = 0
    failed = False
    failure_reason = ""

    for iteration in range(config.iterations):
        live_cells = advance_once(live_cells, iteration, config)
        entity_cells = len(live_cells & entity_zone)
        max_entity_cells = max(max_entity_cells, entity_cells)

        failure_reason = _failure_reason(live_cells, entity_zone, protected_core, config)
        if failure_reason:
            failed = True
            break

        survived_iterations = iteration + 1

        if len(live_cells) > config.max_live_cells:
            failed = True
            failure_reason = "max_live_cells_exceeded"
            break

        if config.render_every and iteration % config.render_every == 0:
            viewport = (
                max(0, entity_left - 20),
                max(0, entity_top - 15),
                min(config.arena_width, entity_left + config.entity_diameter + 30),
                min(config.arena_height, entity_top + config.entity_diameter + 15),
            )
            print(f"\niteration {iteration}")
            print(render(live_cells, config.arena_width, config.arena_height, viewport))

    final_entity_cells = len(live_cells & entity_zone)
    escaped_cells = len(live_cells - entity_zone)
    outside_ratio = _outside_ratio(live_cells, entity_zone)
    if not failed and final_entity_cells < config.min_entity_cells:
        failed = True
        failure_reason = "body_too_small"
    fitness = _fitness(
        survived_iterations=survived_iterations,
        final_entity_cells=final_entity_cells,
        max_entity_cells=max_entity_cells,
        escaped_cells=escaped_cells,
        total_live_cells=len(live_cells),
        target_iterations=config.iterations,
        failed=failed,
    )
    return EvaluationResult(
        fitness=fitness,
        survived_iterations=survived_iterations,
        final_entity_cells=final_entity_cells,
        max_entity_cells=max_entity_cells,
        escaped_cells=escaped_cells,
        total_live_cells=len(live_cells),
        failed=failed,
        failure_reason=failure_reason,
        outside_ratio=outside_ratio,
    )


def _evaluate_genome_compiled(genome: Genome, config: ChallengeConfig) -> EvaluationResult:
    compiled_evaluator = evaluate_lineage_compiled if config.lineage_scoring else evaluate_compiled
    if compiled_evaluator is None:
        raise RuntimeError("compiled evaluator is required for lineage scoring")
    (
        survived_iterations,
        final_entity_cells,
        max_entity_cells,
        escaped_cells,
        total_live_cells,
        failure_code,
        outside_ratio,
    ) = compiled_evaluator(
        genome.cells,
        config.iterations,
        config.arena_width,
        config.arena_height,
        config.entity_diameter,
        config.glider_period,
        config.max_live_cells,
        config.max_outside_ratio,
        config.random_attack,
        config.attack_seed,
        config.min_entity_cells,
    )
    failed = failure_code != 0
    failure_reason = _compiled_failure_reason(failure_code)
    fitness = _fitness(
        survived_iterations=survived_iterations,
        final_entity_cells=final_entity_cells,
        max_entity_cells=max_entity_cells,
        escaped_cells=escaped_cells,
        total_live_cells=total_live_cells,
        target_iterations=config.iterations,
        failed=failed,
    )
    return EvaluationResult(
        fitness=fitness,
        survived_iterations=survived_iterations,
        final_entity_cells=final_entity_cells,
        max_entity_cells=max_entity_cells,
        escaped_cells=escaped_cells,
        total_live_cells=total_live_cells,
        failed=failed,
        failure_reason=failure_reason,
        outside_ratio=outside_ratio,
    )


def _compiled_failure_reason(failure_code: int) -> str:
    if failure_code == FAILURE_STABLE_CORE_MODIFIED:
        return "stable_core_modified"
    if failure_code == FAILURE_OUTSIDE_RATIO_EXCEEDED:
        return "outside_ratio_exceeded"
    if failure_code == FAILURE_MAX_LIVE_CELLS_EXCEEDED:
        return "max_live_cells_exceeded"
    if failure_code == FAILURE_BODY_TOO_SMALL:
        return "body_too_small"
    return ""


def _fitness(
    survived_iterations: int,
    final_entity_cells: int,
    max_entity_cells: int,
    escaped_cells: int,
    total_live_cells: int,
    target_iterations: int,
    failed: bool,
) -> float:
    survival_score = 10000 * (survived_iterations / target_iterations)
    final_score = min(final_entity_cells, 500) * 0.4
    growth_score = min(max_entity_cells, 700) * 0.05
    containment_penalty = min(escaped_cells, 1000) * 0.5
    bloat_penalty = max(0, total_live_cells - 1200) * 0.2
    failure_penalty = 100 if failed else 0
    return (
        survival_score
        + final_score
        + growth_score
        - containment_penalty
        - bloat_penalty
        - failure_penalty
    )


def entity_origin(config: ChallengeConfig) -> tuple[int, int]:
    return (
        (config.arena_width - config.entity_diameter) // 2,
        (config.arena_height - config.entity_diameter) // 2,
    )


def initial_live_cells(genome: Genome, config: ChallengeConfig) -> frozenset[Cell]:
    entity_left, entity_top = entity_origin(config)
    genome_cells = frozenset(
        (entity_left + x, entity_top + y)
        for x, y in genome.cells
        if 0 <= entity_left + x < config.arena_width
        and 0 <= entity_top + y < config.arena_height
    )
    return genome_cells | stable_core(config)


def entity_square(config: ChallengeConfig) -> frozenset[Cell]:
    entity_left, entity_top = entity_origin(config)
    return _rect_zone(
        entity_left,
        entity_top,
        config.entity_diameter,
        config.entity_diameter,
    )


def stable_core(config: ChallengeConfig) -> frozenset[Cell]:
    entity_left, entity_top = entity_origin(config)
    center_x = entity_left + config.entity_diameter // 2 - 1
    center_y = entity_top + config.entity_diameter // 2 - 1
    return _rect_zone(center_x, center_y, 2, 2)


def advance_once(
    live_cells: frozenset[Cell],
    iteration: int,
    config: ChallengeConfig,
) -> frozenset[Cell]:
    if config.glider_period and iteration % config.glider_period == 0:
        if config.random_attack:
            live_cells = live_cells | _random_attacking_glider(iteration, config)
        else:
            live_cells = live_cells | _attacking_glider(
                x=4,
                y=_glider_lane(iteration, config),
                direction="se",
            )
    return step(live_cells, config.arena_width, config.arena_height)


def _failure_reason(
    live_cells: frozenset[Cell],
    entity_zone: frozenset[Cell],
    protected_core: frozenset[Cell],
    config: ChallengeConfig,
) -> str:
    if not protected_core <= live_cells:
        return "stable_core_modified"
    if _outside_ratio(live_cells, entity_zone) > config.max_outside_ratio:
        return "outside_ratio_exceeded"
    return ""


def _outside_ratio(live_cells: frozenset[Cell], entity_zone: frozenset[Cell]) -> float:
    if not live_cells:
        return 0.0
    return len(live_cells - entity_zone) / len(live_cells)


def _rect_zone(left: int, top: int, width: int, height: int) -> frozenset[Cell]:
    return frozenset(
        (x, y)
        for y in range(top, top + height)
        for x in range(left, left + width)
    )


def _attacking_glider(x: int, y: int, direction: str) -> frozenset[Cell]:
    patterns = {
        "se": ((1, 0), (2, 1), (0, 2), (1, 2), (2, 2)),
        "sw": ((1, 0), (0, 1), (2, 2), (1, 2), (0, 2)),
        "ne": ((1, 2), (2, 1), (0, 0), (1, 0), (2, 0)),
        "nw": ((1, 2), (0, 1), (2, 0), (1, 0), (0, 0)),
    }
    return frozenset((x + dx, y + dy) for dx, dy in patterns[direction])


def _random_attacking_glider(iteration: int, config: ChallengeConfig) -> frozenset[Cell]:
    launch_index = iteration // config.glider_period
    entity_left, entity_top = entity_origin(config)
    entity_center_x = entity_left + config.entity_diameter // 2
    entity_center_y = entity_top + config.entity_diameter // 2
    side = _seeded_u32(config.attack_seed, launch_index) % 4
    lane_value = _seeded_u32(config.attack_seed ^ 0xA5A5A5A5, launch_index)

    if side == 0:
        top = max(1, entity_top - 24)
        bottom = min(config.arena_height - 4, entity_top + config.entity_diameter - 3)
        y = top + lane_value % max(1, bottom - top + 1)
        return _attacking_glider(4, y, "se" if y <= entity_center_y else "ne")
    if side == 1:
        top = max(1, entity_top - 24)
        bottom = min(config.arena_height - 4, entity_top + config.entity_diameter - 3)
        y = top + lane_value % max(1, bottom - top + 1)
        return _attacking_glider(config.arena_width - 7, y, "sw" if y <= entity_center_y else "nw")
    if side == 2:
        left = max(1, entity_left - 24)
        right = min(config.arena_width - 4, entity_left + config.entity_diameter - 3)
        x = left + lane_value % max(1, right - left + 1)
        return _attacking_glider(x, 4, "se" if x <= entity_center_x else "sw")

    left = max(1, entity_left - 24)
    right = min(config.arena_width - 4, entity_left + config.entity_diameter - 3)
    x = left + lane_value % max(1, right - left + 1)
    return _attacking_glider(x, config.arena_height - 7, "ne" if x <= entity_center_x else "nw")


def _glider_lane(iteration: int, config: ChallengeConfig) -> int:
    entity_top = (config.arena_height - config.entity_diameter) // 2
    if config.random_attack:
        launch_index = iteration // config.glider_period
        return _random_glider_lane(
            launch_index,
            config.attack_seed,
            config.arena_height,
            entity_top,
            config.entity_diameter,
        )
    lane_count = max(1, config.entity_diameter // 8)
    lane = (iteration // config.glider_period) % lane_count
    return max(1, entity_top - 24 + lane * 6)


def _random_glider_lane(
    launch_index: int,
    attack_seed: int,
    arena_height: int,
    entity_top: int,
    entity_diameter: int,
) -> int:
    top = max(1, entity_top - 24)
    bottom = min(arena_height - 4, entity_top + entity_diameter - 3)
    if bottom <= top:
        return top
    value = _seeded_u32(attack_seed, launch_index)
    return top + value % (bottom - top + 1)


def _seeded_u32(seed: int, index: int) -> int:
    value = (seed & 0xFFFFFFFF) ^ ((index + 1) * 0x9E3779B9)
    value = (value ^ (value >> 16)) * 0x7FEB352D
    value = (value ^ (value >> 15)) * 0x846CA68B
    value = value ^ (value >> 16)
    return value & 0xFFFFFFFF
