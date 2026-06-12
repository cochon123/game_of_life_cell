from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from .genome import Genome
from .life import Cell
from .simulation import (
    ChallengeConfig,
    advance_once,
    entity_origin,
    initial_live_cells,
    stable_core,
)


def record_video(
    genome: Genome,
    config: ChallengeConfig,
    output_path: Path,
    fps: int = 30,
    scale: int = 5,
    keep_frames: bool = False,
) -> Path:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to record video")

    frame_dir = output_path.with_suffix("")
    frame_dir.mkdir(parents=True, exist_ok=True)

    live_cells = initial_live_cells(genome, config)
    for frame in range(config.iterations + 1):
        _write_ppm(frame_dir / f"frame_{frame:05d}.ppm", live_cells, config, scale)
        if frame < config.iterations:
            live_cells = advance_once(live_cells, frame, config)

    output_path.parent.mkdir(parents=True, exist_ok=True)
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
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            str(output_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    if not keep_frames:
        for frame_path in frame_dir.glob("frame_*.ppm"):
            frame_path.unlink()
        frame_dir.rmdir()

    return output_path


def _write_ppm(
    path: Path,
    live_cells: frozenset[Cell],
    config: ChallengeConfig,
    scale: int,
) -> None:
    width = config.arena_width * scale
    height = config.arena_height * scale
    entity_left, entity_top = entity_origin(config)
    entity_right = entity_left + config.entity_diameter
    entity_bottom = entity_top + config.entity_diameter
    protected_core = stable_core(config)

    with path.open("wb") as frame:
        frame.write(f"P6\n{width} {height}\n255\n".encode("ascii"))
        for y in range(config.arena_height):
            row = bytearray()
            for x in range(config.arena_width):
                color = _cell_color(
                    x,
                    y,
                    live=(x, y) in live_cells,
                    in_entity_box=entity_left <= x < entity_right
                    and entity_top <= y < entity_bottom,
                    protected=(x, y) in protected_core,
                )
                row.extend(color * scale)
            scaled_row = bytes(row)
            for _ in range(scale):
                frame.write(scaled_row)


def _cell_color(
    x: int,
    y: int,
    live: bool,
    in_entity_box: bool,
    protected: bool,
) -> bytes:
    if protected and live:
        return bytes((92, 182, 255))
    if protected:
        return bytes((80, 42, 50))
    if live and x < 20:
        return bytes((232, 92, 72))
    if live:
        return bytes((31, 188, 123))
    if in_entity_box:
        return bytes((24, 34, 40))
    return bytes((8, 11, 14))
