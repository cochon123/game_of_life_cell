from __future__ import annotations

import numpy as np
from numba import njit


FAILURE_NONE = 0
FAILURE_STABLE_CORE_MODIFIED = 1
FAILURE_OUTSIDE_RATIO_EXCEEDED = 2
FAILURE_MAX_LIVE_CELLS_EXCEEDED = 3
FAILURE_BODY_TOO_SMALL = 4


def evaluate_compiled(
    genome_cells: frozenset[tuple[int, int]],
    iterations: int,
    arena_width: int,
    arena_height: int,
    entity_diameter: int,
    glider_period: int,
    max_live_cells: int,
    max_outside_ratio: float,
    random_attack: bool,
    attack_seed: int,
    min_entity_cells: int,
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
        random_attack,
        attack_seed,
        min_entity_cells,
    )


def evaluate_lineage_compiled(
    genome_cells: frozenset[tuple[int, int]],
    iterations: int,
    arena_width: int,
    arena_height: int,
    entity_diameter: int,
    glider_period: int,
    max_live_cells: int,
    max_outside_ratio: float,
    random_attack: bool,
    attack_seed: int,
    min_entity_cells: int,
) -> tuple[int, int, int, int, int, int, float]:
    xs = np.fromiter((cell[0] for cell in genome_cells), dtype=np.int64)
    ys = np.fromiter((cell[1] for cell in genome_cells), dtype=np.int64)
    return _evaluate_lineage_compiled(
        xs,
        ys,
        iterations,
        arena_width,
        arena_height,
        entity_diameter,
        glider_period,
        max_live_cells,
        max_outside_ratio,
        random_attack,
        attack_seed,
        min_entity_cells,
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
    random_attack: bool,
    attack_seed: int,
    min_entity_cells: int,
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
            if random_attack:
                live_count = _add_random_attacking_glider(
                    grid,
                    live_cells,
                    live_count,
                    arena_width,
                    arena_height,
                    entity_left,
                    entity_top,
                    entity_diameter,
                    iteration // glider_period,
                    attack_seed,
                )
            else:
                y = _glider_lane(
                    iteration,
                    arena_height,
                    entity_diameter,
                    glider_period,
                    random_attack,
                    attack_seed,
                )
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
    if failure_reason == FAILURE_NONE and final_entity_cells < min_entity_cells:
        failure_reason = FAILURE_BODY_TOO_SMALL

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
def _evaluate_lineage_compiled(
    genome_xs: np.ndarray,
    genome_ys: np.ndarray,
    iterations: int,
    arena_width: int,
    arena_height: int,
    entity_diameter: int,
    glider_period: int,
    max_live_cells: int,
    max_outside_ratio: float,
    random_attack: bool,
    attack_seed: int,
    min_entity_cells: int,
) -> tuple[int, int, int, int, int, int, float]:
    cell_count = arena_width * arena_height
    grid = np.zeros(cell_count, dtype=np.uint8)
    origin = np.zeros(cell_count, dtype=np.uint8)
    neighbors = np.zeros(cell_count, dtype=np.uint8)
    entity_neighbors = np.zeros(cell_count, dtype=np.uint8)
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
        live_count = _add_live_cell_with_origin(
            grid,
            origin,
            live_cells,
            live_count,
            arena_width,
            arena_height,
            x,
            y,
            1,
        )

    live_count = _add_live_cell_with_origin(
        grid, origin, live_cells, live_count, arena_width, arena_height, core_left, core_top, 1
    )
    live_count = _add_live_cell_with_origin(
        grid, origin, live_cells, live_count, arena_width, arena_height, core_left + 1, core_top, 1
    )
    live_count = _add_live_cell_with_origin(
        grid, origin, live_cells, live_count, arena_width, arena_height, core_left, core_top + 1, 1
    )
    live_count = _add_live_cell_with_origin(
        grid,
        origin,
        live_cells,
        live_count,
        arena_width,
        arena_height,
        core_left + 1,
        core_top + 1,
        1,
    )

    entity_lineage_total, entity_cells = _count_lineage_cells(
        live_cells,
        live_count,
        origin,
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
            if random_attack:
                live_count = _add_random_attacking_glider_with_origin(
                    grid,
                    origin,
                    live_cells,
                    live_count,
                    arena_width,
                    arena_height,
                    entity_left,
                    entity_top,
                    entity_diameter,
                    iteration // glider_period,
                    attack_seed,
                )
            else:
                y = _glider_lane(
                    iteration,
                    arena_height,
                    entity_diameter,
                    glider_period,
                    random_attack,
                    attack_seed,
                )
                live_count = _add_attacking_glider_with_origin(
                    grid,
                    origin,
                    live_cells,
                    live_count,
                    arena_width,
                    arena_height,
                    4,
                    y,
                )

        live_count, entity_lineage_total, entity_cells, live_cells, next_live_cells = _step_sparse_lineage(
            grid,
            origin,
            neighbors,
            entity_neighbors,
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

        if entity_cells > max_entity_cells:
            max_entity_cells = entity_cells

        if not _protected_core_alive(grid, arena_width, core_left, core_top):
            failure_reason = FAILURE_STABLE_CORE_MODIFIED
            break

        outside_ratio = 0.0
        if entity_lineage_total != 0:
            outside_ratio = (entity_lineage_total - entity_cells) / entity_lineage_total
        if outside_ratio > max_outside_ratio:
            failure_reason = FAILURE_OUTSIDE_RATIO_EXCEEDED
            break

        survived_iterations = iteration + 1

        if live_count > max_live_cells:
            failure_reason = FAILURE_MAX_LIVE_CELLS_EXCEEDED
            break

    final_total_live_cells = live_count
    final_entity_lineage_total, final_entity_cells = _count_lineage_cells(
        live_cells,
        live_count,
        origin,
        arena_width,
        entity_left,
        entity_top,
        entity_right,
        entity_bottom,
    )
    escaped_cells = final_entity_lineage_total - final_entity_cells
    final_outside_ratio = 0.0
    if final_entity_lineage_total != 0:
        final_outside_ratio = escaped_cells / final_entity_lineage_total
    if failure_reason == FAILURE_NONE and final_entity_cells < min_entity_cells:
        failure_reason = FAILURE_BODY_TOO_SMALL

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
def _step_sparse_lineage(
    grid: np.ndarray,
    origin: np.ndarray,
    neighbors: np.ndarray,
    entity_neighbors: np.ndarray,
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
) -> tuple[int, int, int, np.ndarray, np.ndarray]:
    candidate_count = 0
    for i in range(live_count):
        index = live_cells[i]
        y = index // width
        x = index - y * width
        parent_is_entity = origin[index] == 1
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
                    if parent_is_entity:
                        entity_neighbors[neighbor_index] += 1
                    if candidate_marks[neighbor_index] == 0:
                        candidate_marks[neighbor_index] = 1
                        candidate_cells[candidate_count] = neighbor_index
                        candidate_count += 1

    next_count = 0
    entity_lineage_count = 0
    entity_inside_count = 0
    for i in range(candidate_count):
        index = candidate_cells[i]
        count = neighbors[index]
        alive = count == 3 or (count == 2 and grid[index] == 1)
        next_origin = 0
        if alive:
            if grid[index] == 1:
                next_origin = origin[index]
            elif entity_neighbors[index] * 2 >= count:
                next_origin = 1
            next_live_cells[next_count] = index
            next_count += 1
            if next_origin == 1:
                entity_lineage_count += 1
                y = index // width
                x = index - y * width
                if entity_left <= x < entity_right and entity_top <= y < entity_bottom:
                    entity_inside_count += 1
        origin[index] = next_origin
        neighbors[index] = 0
        entity_neighbors[index] = 0
        candidate_marks[index] = 0

    for i in range(live_count):
        index = live_cells[i]
        grid[index] = 0
    for i in range(next_count):
        grid[next_live_cells[i]] = 1

    return next_count, entity_lineage_count, entity_inside_count, next_live_cells, live_cells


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
def _count_lineage_cells(
    live_cells: np.ndarray,
    live_count: int,
    origin: np.ndarray,
    width: int,
    entity_left: int,
    entity_top: int,
    entity_right: int,
    entity_bottom: int,
) -> tuple[int, int]:
    lineage = 0
    inside = 0
    for i in range(live_count):
        index = live_cells[i]
        if origin[index] != 1:
            continue
        lineage += 1
        y = index // width
        x = index - y * width
        if entity_left <= x < entity_right and entity_top <= y < entity_bottom:
            inside += 1
    return lineage, inside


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
def _add_random_attacking_glider(
    grid: np.ndarray,
    live_cells: np.ndarray,
    live_count: int,
    width: int,
    height: int,
    entity_left: int,
    entity_top: int,
    entity_diameter: int,
    launch_index: int,
    attack_seed: int,
) -> int:
    side = _seeded_u32(attack_seed, launch_index) % 4
    lane_value = _seeded_u32(attack_seed ^ 0xA5A5A5A5, launch_index)
    entity_center_x = entity_left + entity_diameter // 2
    entity_center_y = entity_top + entity_diameter // 2

    if side == 0:
        top = max(1, entity_top - 24)
        bottom = min(height - 4, entity_top + entity_diameter - 3)
        y = top + lane_value % max(1, bottom - top + 1)
        direction = 0 if y <= entity_center_y else 2
        return _add_directional_glider(grid, live_cells, live_count, width, height, 4, y, direction)
    if side == 1:
        top = max(1, entity_top - 24)
        bottom = min(height - 4, entity_top + entity_diameter - 3)
        y = top + lane_value % max(1, bottom - top + 1)
        direction = 1 if y <= entity_center_y else 3
        return _add_directional_glider(
            grid, live_cells, live_count, width, height, width - 7, y, direction
        )
    if side == 2:
        left = max(1, entity_left - 24)
        right = min(width - 4, entity_left + entity_diameter - 3)
        x = left + lane_value % max(1, right - left + 1)
        direction = 0 if x <= entity_center_x else 1
        return _add_directional_glider(grid, live_cells, live_count, width, height, x, 4, direction)

    left = max(1, entity_left - 24)
    right = min(width - 4, entity_left + entity_diameter - 3)
    x = left + lane_value % max(1, right - left + 1)
    direction = 2 if x <= entity_center_x else 3
    return _add_directional_glider(
        grid, live_cells, live_count, width, height, x, height - 7, direction
    )


@njit(cache=True)
def _add_directional_glider(
    grid: np.ndarray,
    live_cells: np.ndarray,
    live_count: int,
    width: int,
    height: int,
    x: int,
    y: int,
    direction: int,
) -> int:
    if direction == 0:
        live_count = _add_live_cell(grid, live_cells, live_count, width, height, x + 1, y)
        live_count = _add_live_cell(grid, live_cells, live_count, width, height, x + 2, y + 1)
        live_count = _add_live_cell(grid, live_cells, live_count, width, height, x, y + 2)
        live_count = _add_live_cell(grid, live_cells, live_count, width, height, x + 1, y + 2)
        live_count = _add_live_cell(grid, live_cells, live_count, width, height, x + 2, y + 2)
    elif direction == 1:
        live_count = _add_live_cell(grid, live_cells, live_count, width, height, x + 1, y)
        live_count = _add_live_cell(grid, live_cells, live_count, width, height, x, y + 1)
        live_count = _add_live_cell(grid, live_cells, live_count, width, height, x + 2, y + 2)
        live_count = _add_live_cell(grid, live_cells, live_count, width, height, x + 1, y + 2)
        live_count = _add_live_cell(grid, live_cells, live_count, width, height, x, y + 2)
    elif direction == 2:
        live_count = _add_live_cell(grid, live_cells, live_count, width, height, x + 1, y + 2)
        live_count = _add_live_cell(grid, live_cells, live_count, width, height, x + 2, y + 1)
        live_count = _add_live_cell(grid, live_cells, live_count, width, height, x, y)
        live_count = _add_live_cell(grid, live_cells, live_count, width, height, x + 1, y)
        live_count = _add_live_cell(grid, live_cells, live_count, width, height, x + 2, y)
    else:
        live_count = _add_live_cell(grid, live_cells, live_count, width, height, x + 1, y + 2)
        live_count = _add_live_cell(grid, live_cells, live_count, width, height, x, y + 1)
        live_count = _add_live_cell(grid, live_cells, live_count, width, height, x + 2, y)
        live_count = _add_live_cell(grid, live_cells, live_count, width, height, x + 1, y)
        live_count = _add_live_cell(grid, live_cells, live_count, width, height, x, y)
    return live_count


@njit(cache=True)
def _add_attacking_glider_with_origin(
    grid: np.ndarray,
    origin: np.ndarray,
    live_cells: np.ndarray,
    live_count: int,
    width: int,
    height: int,
    x: int,
    y: int,
) -> int:
    live_count = _add_live_cell_with_origin(
        grid, origin, live_cells, live_count, width, height, x + 1, y, 2
    )
    live_count = _add_live_cell_with_origin(
        grid, origin, live_cells, live_count, width, height, x + 2, y + 1, 2
    )
    live_count = _add_live_cell_with_origin(
        grid, origin, live_cells, live_count, width, height, x, y + 2, 2
    )
    live_count = _add_live_cell_with_origin(
        grid, origin, live_cells, live_count, width, height, x + 1, y + 2, 2
    )
    live_count = _add_live_cell_with_origin(
        grid, origin, live_cells, live_count, width, height, x + 2, y + 2, 2
    )
    return live_count


@njit(cache=True)
def _add_random_attacking_glider_with_origin(
    grid: np.ndarray,
    origin: np.ndarray,
    live_cells: np.ndarray,
    live_count: int,
    width: int,
    height: int,
    entity_left: int,
    entity_top: int,
    entity_diameter: int,
    launch_index: int,
    attack_seed: int,
) -> int:
    side = _seeded_u32(attack_seed, launch_index) % 4
    lane_value = _seeded_u32(attack_seed ^ 0xA5A5A5A5, launch_index)
    entity_center_x = entity_left + entity_diameter // 2
    entity_center_y = entity_top + entity_diameter // 2

    if side == 0:
        top = max(1, entity_top - 24)
        bottom = min(height - 4, entity_top + entity_diameter - 3)
        y = top + lane_value % max(1, bottom - top + 1)
        direction = 0 if y <= entity_center_y else 2
        return _add_directional_glider_with_origin(
            grid, origin, live_cells, live_count, width, height, 4, y, direction
        )
    if side == 1:
        top = max(1, entity_top - 24)
        bottom = min(height - 4, entity_top + entity_diameter - 3)
        y = top + lane_value % max(1, bottom - top + 1)
        direction = 1 if y <= entity_center_y else 3
        return _add_directional_glider_with_origin(
            grid, origin, live_cells, live_count, width, height, width - 7, y, direction
        )
    if side == 2:
        left = max(1, entity_left - 24)
        right = min(width - 4, entity_left + entity_diameter - 3)
        x = left + lane_value % max(1, right - left + 1)
        direction = 0 if x <= entity_center_x else 1
        return _add_directional_glider_with_origin(
            grid, origin, live_cells, live_count, width, height, x, 4, direction
        )

    left = max(1, entity_left - 24)
    right = min(width - 4, entity_left + entity_diameter - 3)
    x = left + lane_value % max(1, right - left + 1)
    direction = 2 if x <= entity_center_x else 3
    return _add_directional_glider_with_origin(
        grid, origin, live_cells, live_count, width, height, x, height - 7, direction
    )


@njit(cache=True)
def _add_directional_glider_with_origin(
    grid: np.ndarray,
    origin: np.ndarray,
    live_cells: np.ndarray,
    live_count: int,
    width: int,
    height: int,
    x: int,
    y: int,
    direction: int,
) -> int:
    if direction == 0:
        cells = ((1, 0), (2, 1), (0, 2), (1, 2), (2, 2))
    elif direction == 1:
        cells = ((1, 0), (0, 1), (2, 2), (1, 2), (0, 2))
    elif direction == 2:
        cells = ((1, 2), (2, 1), (0, 0), (1, 0), (2, 0))
    else:
        cells = ((1, 2), (0, 1), (2, 0), (1, 0), (0, 0))
    for dx, dy in cells:
        live_count = _add_live_cell_with_origin(
            grid, origin, live_cells, live_count, width, height, x + dx, y + dy, 2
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
def _add_live_cell_with_origin(
    grid: np.ndarray,
    origin: np.ndarray,
    live_cells: np.ndarray,
    live_count: int,
    width: int,
    height: int,
    x: int,
    y: int,
    cell_origin: int,
) -> int:
    if 0 <= x < width and 0 <= y < height:
        index = y * width + x
        if grid[index] == 0:
            grid[index] = 1
            origin[index] = cell_origin
            live_cells[live_count] = index
            live_count += 1
        elif origin[index] != 1:
            origin[index] = cell_origin
    return live_count


@njit(cache=True)
def _glider_lane(
    iteration: int,
    arena_height: int,
    entity_diameter: int,
    glider_period: int,
    random_attack: bool,
    attack_seed: int,
) -> int:
    entity_top = (arena_height - entity_diameter) // 2
    if random_attack:
        launch_index = iteration // glider_period
        return _random_glider_lane(
            launch_index,
            attack_seed,
            arena_height,
            entity_top,
            entity_diameter,
        )
    lane_count = max(1, entity_diameter // 8)
    lane = (iteration // glider_period) % lane_count
    return max(1, entity_top - 24 + lane * 6)


@njit(cache=True)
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


@njit(cache=True)
def _seeded_u32(seed: int, index: int) -> int:
    value = (seed & 0xFFFFFFFF) ^ ((index + 1) * 0x9E3779B9)
    value = (value ^ (value >> 16)) * 0x7FEB352D
    value = (value ^ (value >> 15)) * 0x846CA68B
    value = value ^ (value >> 16)
    return value & 0xFFFFFFFF
