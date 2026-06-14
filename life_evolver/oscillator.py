from __future__ import annotations

import json
import random
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .life import Cell, step


Pattern = frozenset[Cell]


@dataclass(frozen=True)
class CycleResult:
    found: bool
    starts_repeating: bool
    kind: str
    period: int
    displacement: tuple[int, int]
    first_seen: int
    generation: int
    final_population: int
    max_population: int
    max_width: int
    max_height: int

    def score(self) -> float:
        if not self.found or not self.starts_repeating:
            return 0.0
        if self.kind == "still_life":
            return 0.2
        compactness = 1.0 / max(1, self.max_width * self.max_height)
        period_bonus = min(self.period, 64) / 64
        population_bonus = min(self.final_population, 80) / 80
        spaceship_bonus = 0.25 if self.kind == "spaceship" else 0.0
        return 1.0 + period_bonus + population_bonus + compactness + spaceship_bonus

    def to_dict(self) -> dict[str, object]:
        return {
            "found": self.found,
            "starts_repeating": self.starts_repeating,
            "kind": self.kind,
            "period": self.period,
            "displacement": list(self.displacement),
            "first_seen": self.first_seen,
            "generation": self.generation,
            "final_population": self.final_population,
            "max_population": self.max_population,
            "max_width": self.max_width,
            "max_height": self.max_height,
            "score": self.score(),
        }


@dataclass(frozen=True)
class SearchConfig:
    attempts: int
    max_steps: int
    seed: int
    output_dir: Path
    width: int = 12
    height: int = 12
    density: float = 0.25
    mutation_rate: float = 0.08
    seed_pattern: Pattern | None = None
    keep_still_lifes: bool = False
    min_period: int = 2
    min_population: int = 1
    connected_only: bool = False
    reject_known_small: bool = False


def search_oscillators(config: SearchConfig) -> list[tuple[Pattern, CycleResult]]:
    rng = random.Random(config.seed)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    discoveries_dir = config.output_dir / "discoveries"
    discoveries_dir.mkdir(exist_ok=True)
    stats_path = config.output_dir / "search.jsonl"

    archive: dict[tuple[Pattern, str, int, tuple[int, int]], tuple[Pattern, CycleResult]] = {}
    parents: list[Pattern] = []

    with stats_path.open("w", encoding="utf-8") as stats_file:
        for attempt in range(config.attempts):
            candidate = _candidate(config, parents, rng)
            result = analyze_pattern(candidate, config.max_steps)
            if _accepted(candidate, result, config):
                key = (_canonical(candidate)[0], result.kind, result.period, result.displacement)
                current = archive.get(key)
                if current is None or result.score() > current[1].score():
                    archive[key] = (candidate, result)
                    parents.append(candidate)
                    _save_discovery(discoveries_dir, len(archive), candidate, result)

            record = {
                "attempt": attempt,
                "archive_size": len(archive),
                "result": result.to_dict(),
                "population": len(candidate),
            }
            stats_file.write(json.dumps(record) + "\n")
            if attempt % 100 == 0 or result.found:
                stats_file.flush()
                print(
                    "attempt={attempt} archive={archive} found={found} start={start} kind={kind} "
                    "period={period} displacement={displacement} score={score:.3f}".format(
                        attempt=attempt,
                        archive=len(archive),
                        found=result.found,
                        start=result.starts_repeating,
                        kind=result.kind,
                        period=result.period,
                        displacement=result.displacement,
                        score=result.score(),
                    )
                )

    summary = sorted(archive.values(), key=lambda item: item[1].score(), reverse=True)
    (config.output_dir / "summary.json").write_text(
        json.dumps(
            [
                {"index": index + 1, "result": result.to_dict(), "cells": _cells_to_lists(pattern)}
                for index, (pattern, result) in enumerate(summary)
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    return summary


def analyze_pattern(pattern: Pattern, max_steps: int) -> CycleResult:
    if not pattern:
        return _empty_result()

    current = _shift(normalize(pattern), max_steps + 8, max_steps + 8)
    seen: dict[Pattern, tuple[int, tuple[int, int]]] = {}
    max_population = len(current)
    max_width, max_height = bounding_size(current)

    for generation in range(max_steps + 1):
        canonical, origin = _canonical(current)
        previous = seen.get(canonical)
        if previous is not None:
            first_seen, previous_origin = previous
            period = generation - first_seen
            displacement = (origin[0] - previous_origin[0], origin[1] - previous_origin[1])
            kind = "still_life" if period == 1 and displacement == (0, 0) else "oscillator"
            if displacement != (0, 0):
                kind = "spaceship"
            return CycleResult(
                found=True,
                starts_repeating=first_seen == 0,
                kind=kind,
                period=period,
                displacement=displacement,
                first_seen=first_seen,
                generation=generation,
                final_population=len(current),
                max_population=max_population,
                max_width=max_width,
                max_height=max_height,
            )

        seen[canonical] = (generation, origin)
        current = step(current, width=512, height=512)
        max_population = max(max_population, len(current))
        width, height = bounding_size(current)
        max_width = max(max_width, width)
        max_height = max(max_height, height)
        if not current or len(current) > 400:
            break

    return CycleResult(
        found=False,
        starts_repeating=False,
        kind="none",
        period=0,
        displacement=(0, 0),
        first_seen=-1,
        generation=max_steps,
        final_population=len(current),
        max_population=max_population,
        max_width=max_width,
        max_height=max_height,
    )


def locally_novel(pattern: Pattern, result: CycleResult) -> bool:
    pattern = normalize(pattern)
    if result.kind == "still_life":
        return False
    if pattern in _known_small_patterns():
        return False
    if len(pattern) <= 6 and result.period <= 2:
        return False
    return True


def normalize(pattern: Pattern) -> Pattern:
    return _canonical(pattern)[0]


def bounding_size(pattern: Pattern) -> tuple[int, int]:
    if not pattern:
        return (0, 0)
    xs = [x for x, _ in pattern]
    ys = [y for _, y in pattern]
    return (max(xs) - min(xs) + 1, max(ys) - min(ys) + 1)


def load_pattern(path: Path) -> Pattern:
    payload = json.loads(path.read_text(encoding="utf-8"))
    cells = payload.get("cells", payload)
    return normalize(frozenset((int(x), int(y)) for x, y in cells))


def connected_components(pattern: Pattern) -> list[Pattern]:
    remaining = set(pattern)
    components: list[Pattern] = []
    while remaining:
        start = remaining.pop()
        stack = [start]
        component = {start}
        while stack:
            x, y = stack.pop()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    neighbor = (x + dx, y + dy)
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        component.add(neighbor)
                        stack.append(neighbor)
        components.append(normalize(frozenset(component)))
    return components


def save_pattern_json(path: Path, pattern: Pattern, result: CycleResult | None = None) -> None:
    payload: dict[str, object] = {
        "format": "life-pattern-v1",
        "cells": _cells_to_lists(normalize(pattern)),
    }
    if result is not None:
        payload["result"] = result.to_dict()
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def save_rle(path: Path, pattern: Pattern, name: str = "discovery") -> None:
    pattern = normalize(pattern)
    width, height = bounding_size(pattern)
    live = set(pattern)
    lines = [f"#N {name}", f"x = {width}, y = {height}, rule = B3/S23"]
    body = []
    for y in range(height):
        run_char = None
        run_count = 0
        for x in range(width):
            char = "o" if (x, y) in live else "b"
            if char == run_char:
                run_count += 1
            else:
                if run_char is not None:
                    body.append(_rle_token(run_count, run_char))
                run_char = char
                run_count = 1
        if run_char is not None:
            body.append(_rle_token(run_count, run_char))
        if y != height - 1:
            body.append("$")
    body.append("!")
    lines.append(_wrap_rle("".join(body)))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def record_pattern(
    pattern: Pattern,
    output_path: Path,
    steps: int,
    fps: int = 12,
    scale: int = 14,
    margin: int = 8,
) -> Path:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to record video")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame_dir = output_path.with_suffix("")
    frame_dir.mkdir(parents=True, exist_ok=True)
    current = normalize(pattern)
    for frame in range(steps + 1):
        _write_pattern_ppm(frame_dir / f"frame_{frame:05d}.ppm", current, scale, margin)
        current = step(_shift(current, margin, margin), width=512, height=512)
        current = normalize(current)

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(frame_dir / "frame_%05d.ppm"),
            "-pix_fmt",
            "yuv420p",
            str(output_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for frame_path in frame_dir.glob("frame_*.ppm"):
        frame_path.unlink()
    frame_dir.rmdir()
    return output_path


def _candidate(config: SearchConfig, parents: list[Pattern], rng: random.Random) -> Pattern:
    if config.seed_pattern is not None and (not parents or rng.random() < 0.55):
        return mutate_pattern(config.seed_pattern, config.width, config.height, config.mutation_rate, rng)
    if parents and rng.random() < 0.75:
        parent = rng.choice(parents)
        return mutate_pattern(parent, config.width, config.height, config.mutation_rate, rng)
    return random_pattern(config.width, config.height, config.density, rng)


def _accepted(pattern: Pattern, result: CycleResult, config: SearchConfig) -> bool:
    if not result.found or not result.starts_repeating:
        return False
    if not config.keep_still_lifes and result.kind == "still_life":
        return False
    if result.period < config.min_period:
        return False
    if len(pattern) < config.min_population:
        return False
    if config.connected_only and len(connected_components(pattern)) != 1:
        return False
    if config.reject_known_small and not locally_novel(pattern, result):
        return False
    return True


def random_pattern(width: int, height: int, density: float, rng: random.Random) -> Pattern:
    return normalize(
        frozenset((x, y) for y in range(height) for x in range(width) if rng.random() < density)
    )


def mutate_pattern(
    pattern: Pattern,
    width: int,
    height: int,
    mutation_rate: float,
    rng: random.Random,
) -> Pattern:
    pattern = normalize(pattern)
    cells = set(pattern)
    current_width, current_height = bounding_size(pattern)
    width = max(width, current_width + 4)
    height = max(height, current_height + 4)
    shifted = {(x + 2, y + 2) for x, y in cells}
    for y in range(height):
        for x in range(width):
            if rng.random() < mutation_rate:
                cell = (x, y)
                if cell in shifted:
                    shifted.remove(cell)
                else:
                    shifted.add(cell)
    return normalize(frozenset(shifted))


def _save_discovery(directory: Path, index: int, pattern: Pattern, result: CycleResult) -> None:
    stem = f"{index:04d}-{result.kind}-p{result.period}-dx{result.displacement[0]}-dy{result.displacement[1]}"
    save_pattern_json(directory / f"{stem}.json", pattern, result)
    save_rle(directory / f"{stem}.rle", pattern, stem)


def _canonical(pattern: Pattern) -> tuple[Pattern, tuple[int, int]]:
    if not pattern:
        return frozenset(), (0, 0)
    min_x = min(x for x, _ in pattern)
    min_y = min(y for _, y in pattern)
    return frozenset((x - min_x, y - min_y) for x, y in pattern), (min_x, min_y)


def _shift(pattern: Pattern, dx: int, dy: int) -> Pattern:
    return frozenset((x + dx, y + dy) for x, y in pattern)


def _cells_to_lists(pattern: Pattern) -> list[list[int]]:
    return [[x, y] for x, y in sorted(pattern)]


def _empty_result() -> CycleResult:
    return CycleResult(False, False, "none", 0, (0, 0), -1, 0, 0, 0, 0, 0)


def _known_small_patterns() -> set[Pattern]:
    block = frozenset({(0, 0), (1, 0), (0, 1), (1, 1)})
    blinker_h = frozenset({(0, 0), (1, 0), (2, 0)})
    blinker_v = frozenset({(0, 0), (0, 1), (0, 2)})
    glider_se = frozenset({(1, 0), (2, 1), (0, 2), (1, 2), (2, 2)})
    toad = frozenset({(1, 1), (2, 1), (3, 1), (0, 2), (1, 2), (2, 2)})
    beacon = frozenset({(0, 0), (1, 0), (0, 1), (3, 2), (2, 3), (3, 3)})
    boat = frozenset({(0, 0), (1, 0), (0, 1), (2, 1), (1, 2)})
    tub = frozenset({(1, 0), (0, 1), (2, 1), (1, 2)})
    patterns = {block, blinker_h, blinker_v, glider_se, toad, beacon, boat, tub}
    variants: set[Pattern] = set()
    for pattern in patterns:
        variants.update(_symmetry_variants(pattern))
    return variants


def _symmetry_variants(pattern: Pattern) -> set[Pattern]:
    transforms = []
    for x, y in pattern:
        transforms.append(
            (
                (x, y),
                (x, -y),
                (-x, y),
                (-x, -y),
                (y, x),
                (y, -x),
                (-y, x),
                (-y, -x),
            )
        )
    variants = set()
    for index in range(8):
        variants.add(normalize(frozenset(points[index] for points in transforms)))
    return variants


def _rle_token(count: int, char: str) -> str:
    return char if count == 1 else f"{count}{char}"


def _wrap_rle(text: str, width: int = 70) -> str:
    return "\n".join(text[index : index + width] for index in range(0, len(text), width))


def _write_pattern_ppm(path: Path, pattern: Pattern, scale: int, margin: int) -> None:
    width, height = bounding_size(pattern)
    canvas_width = max(1, width + margin * 2)
    canvas_height = max(1, height + margin * 2)
    shifted = _shift(normalize(pattern), margin, margin)
    with path.open("wb") as frame:
        frame.write(f"P6\n{canvas_width * scale} {canvas_height * scale}\n255\n".encode("ascii"))
        for y in range(canvas_height):
            row = bytearray()
            for x in range(canvas_width):
                color = bytes((42, 205, 133)) if (x, y) in shifted else bytes((8, 11, 14))
                row.extend(color * scale)
            scaled_row = bytes(row)
            for _ in range(scale):
                frame.write(scaled_row)
