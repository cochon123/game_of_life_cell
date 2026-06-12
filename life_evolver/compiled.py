from __future__ import annotations

import numpy as np
from numba import njit


FAILURE_NONE = 0
FAILURE_STABLE_CORE_MODIFIED = 1
FAILURE_OUTSIDE_RATIO_EXCEEDED = 2
FAILURE_MAX_LIVE_CELLS_EXCEEDED = 3


def evaluate_compiled(
    genome_cells: frozenset[tuple[int, int]],
    iterations: int,
    arena_width: int,
    arena_height: int,
    entity_diameter: int,
    glider_period: int,
    max_live_cells: int,
    max_outside_ratio: float,
) -> tuple[int, int, int, int, int, int, float]:
    xs = np.fromiter((cell[0] for cell in genome_cells), dtype=np.int64)
    ys = np.fromiter((cell[1] for cell in genome_cells), dtype=np.int64)
    return _evaluate_compiled(
        xs,
        ys,
        iterations,
        arena_width,
        arena_height,
        entity_diameter,
        glider_period,
        max_live_cells,
        max_outside_ratio,
    )


@njit(cache=True)
def _evaluate_compiled(
    genome_xs: np.ndarray,
    genome_ys: np.ndarray,
    iterations: int,
    arena_width: int,
    arena_height: int,
    entity_diameter: int,
    glider_period: int,
    max_live_cells: int,
    max_outside_ratio: float,
) -> tuple[int, int, int, int, int, int, float]:
    cell_count = arena_width * arena_height
    grid = np.zeros(cell_count, dtype=np.uint8)
    neighbors = np.zeros(cell_count, dtype=np.uint8)
    candidate_marks = np.zeros(cell_count, dtype=np.uint8)
    live_cells = np.empty(cell_count, dtype=np.int64)
    next_live_cells = np.empty(cell_count, dtype=np.int64)
    candidate_cells = np.empty(cell_count, dtype=np.int64)

    entity_left = (arena_width - entity_diameter) // 2
    entity_top = (arena_height - entity_diameter) // 2
    entity_right = entity_left + entity_diameter
    entity_bottom = entity_top + entity_diameter
    core_left = entity_left + entity_diameter // 2 - 1
    core_top = entity_top + entity_diameter // 2 - 1

    live_count = 0
    for i in range(genome_xs.shape[0]):
        x = entity_left + genome_xs[i]
        y = entity_top + genome_ys[i]
        live_count = _add_live_cell(
            grid,
            live_cells,
            live_count,
            arena_width,
            arena_height,
            x,
            y,
        )

    live_count = _add_live_cell(
        grid,
        live_cells,
        live_count,
        arena_width,
        arena_height,
        core_left,
        core_top,
    )
    live_count = _add_live_cell(
        grid,
        live_cells,
        live_count,
        arena_width,
        arena_height,
        core_left + 1,
        core_top,
    )
    live_count = _add_live_cell(
        grid,
        live_cells,
        live_count,
        arena_width,
        arena_height,
        core_left,
        core_top + 1,
    )
    live_count = _add_live_cell(
        grid,
        live_cells,
        live_count,
        arena_width,
        arena_height,
        core_left + 1,
        core_top + 1,
    )

    total_live_cells = live_count
    entity_cells = _count_entity_cells(
        live_cells,
        live_count,
        arena_width,
        entity_left,
        entity_top,
        entity_right,
        entity_bottom,
    )
    max_entity_cells = entity_cells
    survived_iterations = 0
    failure_reason = FAILURE_NONE

    for iteration in range(iterations):
        if glider_period != 0 and iteration % glider_period == 0:
            y = _glider_lane(iteration, arena_height, entity_diameter, glider_period)
            live_count = _add_attacking_glider(
                grid,
                live_cells,
                live_count,
                arena_width,
                arena_height,
                4,
                y,
            )

        live_count, entity_cells, live_cells, next_live_cells = _step_sparse(
            grid,
            neighbors,
            candidate_marks,
            live_cells,
            next_live_cells,
            candidate_cells,
            live_count,
            arena_width,
            arena_height,
            entity_left,
            entity_top,
            entity_right,
            entity_bottom,
        )
        total_live_cells = live_count

        if entity_cells > max_entity_cells:
            max_entity_cells = entity_cells

        if not _protected_core_alive(grid, arena_width, core_left, core_top):
            failure_reason = FAILURE_STABLE_CORE_MODIFIED
            break

        outside_ratio = 0.0
        if total_live_cells != 0:
            outside_ratio = (total_live_cells - entity_cells) / total_live_cells
        if outside_ratio > max_outside_ratio:
            failure_reason = FAILURE_OUTSIDE_RATIO_EXCEEDED
            break

        survived_iterations = iteration + 1

        if total_live_cells > max_live_cells:
            failure_reason = FAILURE_MAX_LIVE_CELLS_EXCEEDED
            break

    final_total_live_cells = live_count
    final_entity_cells = _count_entity_cells(
        live_cells,
        live_count,
        arena_width,
        entity_left,
        entity_top,
        entity_right,
        entity_bottom,
    )
    escaped_cells = final_total_live_cells - final_entity_cells
    final_outside_ratio = 0.0
    if final_total_live_cells != 0:
        final_outside_ratio = escaped_cells / final_total_live_cells

    return (
        survived_iterations,
        final_entity_cells,
        max_entity_cells,
        escaped_cells,
        final_total_live_cells,
        failure_reason,
        final_outside_ratio,
    )


@njit(cache=True)
def _step_sparse(
    grid: np.ndarray,
    neighbors: np.ndarray,
    candidate_marks: np.ndarray,
    live_cells: np.ndarray,
    next_live_cells: np.ndarray,
    candidate_cells: np.ndarray,
    live_count: int,
    width: int,
    height: int,
    entity_left: int,
    entity_top: int,
    entity_right: int,
    entity_bottom: int,
) -> tuple[int, int, np.ndarray, np.ndarray]:
    candidate_count = 0
    for i in range(live_count):
        index = live_cells[i]
        y = index // width
        x = index - y * width
        for dy in range(-1, 2):
            ny = y + dy
            if ny < 0 or ny >= height:
                continue
            for dx in range(-1, 2):
                if dx == 0 and dy == 0:
                    continue
                nx = x + dx
                if 0 <= nx < width:
                    neighbor_index = ny * width + nx
                    neighbors[neighbor_index] += 1
                    if candidate_marks[neighbor_index] == 0:
                        candidate_marks[neighbor_index] = 1
                        candidate_cells[candidate_count] = neighbor_index
                        candidate_count += 1

    next_count = 0
    entity_count = 0
    for i in range(candidate_count):
        index = candidate_cells[i]
        count = neighbors[index]
        if count == 3 or (count == 2 and grid[index] == 1):
            next_live_cells[next_count] = index
            next_count += 1
            y = index // width
            x = index - y * width
            if entity_left <= x < entity_right and entity_top <= y < entity_bottom:
                entity_count += 1
        neighbors[index] = 0
        candidate_marks[index] = 0

    for i in range(live_count):
        grid[live_cells[i]] = 0
    for i in range(next_count):
        grid[next_live_cells[i]] = 1

    return next_count, entity_count, next_live_cells, live_cells


@njit(cache=True)
def _count_entity_cells(
    live_cells: np.ndarray,
    live_count: int,
    width: int,
    entity_left: int,
    entity_top: int,
    entity_right: int,
    entity_bottom: int,
) -> int:
    entity = 0
    for i in range(live_count):
        index = live_cells[i]
        y = index // width
        x = index - y * width
        if entity_left <= x < entity_right and entity_top <= y < entity_bottom:
            entity += 1
    return entity


@njit(cache=True)
def _protected_core_alive(
    grid: np.ndarray,
    width: int,
    core_left: int,
    core_top: int,
) -> bool:
    top_left = core_top * width + core_left
    return (
        grid[top_left] == 1
        and grid[top_left + 1] == 1
        and grid[top_left + width] == 1
        and grid[top_left + width + 1] == 1
    )


@njit(cache=True)
def _add_attacking_glider(
    grid: np.ndarray,
    live_cells: np.ndarray,
    live_count: int,
    width: int,
    height: int,
    x: int,
    y: int,
) -> int:
    live_count = _add_live_cell(grid, live_cells, live_count, width, height, x + 1, y)
    live_count = _add_live_cell(
        grid,
        live_cells,
        live_count,
        width,
        height,
        x + 2,
        y + 1,
    )
    live_count = _add_live_cell(grid, live_cells, live_count, width, height, x, y + 2)
    live_count = _add_live_cell(
        grid,
        live_cells,
        live_count,
        width,
        height,
        x + 1,
        y + 2,
    )
    live_count = _add_live_cell(
        grid,
        live_cells,
        live_count,
        width,
        height,
        x + 2,
        y + 2,
    )
    return live_count


@njit(cache=True)
def _add_live_cell(
    grid: np.ndarray,
    live_cells: np.ndarray,
    live_count: int,
    width: int,
    height: int,
    x: int,
    y: int,
) -> int:
    if 0 <= x < width and 0 <= y < height:
        index = y * width + x
        if grid[index] == 0:
            grid[index] = 1
            live_cells[live_count] = index
            live_count += 1
    return live_count


@njit(cache=True)
def _glider_lane(
    iteration: int,
    arena_height: int,
    entity_diameter: int,
    glider_period: int,
) -> int:
    entity_top = (arena_height - entity_diameter) // 2
    lane_count = max(1, entity_diameter // 8)
    lane = (iteration // glider_period) % lane_count
    return max(1, entity_top - 24 + lane * 6)
