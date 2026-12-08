"""Standalone 12-second sequential animation demo for Fridge.exe."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import bpy

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.entertainment.blender.animations import (  # noqa: E402
    animate_idle,
    animate_jump,
    animate_panic,
    animate_shock,
    animate_talk,
    animate_walk,
)
from src.entertainment.blender.characters.fridge import setup_preview_scene  # noqa: E402


def render_animation_demo(
    *,
    output_path: Path | str = Path("outputs/testing/glitchverse/animation_demo.mp4"),
    fps: int = 24,
    samples: int = 16,
) -> dict[str, Any]:
    """Render all six Fridge.exe actions sequentially in a 12-second 540x960 MP4."""
    resolved_out = Path(output_path).resolve()
    resolved_out.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=resolved_out.parent, prefix=".frames_demo_") as tmp_dir:
        frames_dir = Path(tmp_dir)
        scene, fridge, _ = setup_preview_scene(
            output_path=frames_dir / "frame_",
            samples=samples,
        )
        scene.render.resolution_x = 540
        scene.render.resolution_y = 960
        scene.render.resolution_percentage = 100
        scene.render.fps = fps
        scene.frame_start = 1
        scene.frame_end = 12 * fps  # 288 frames = 12 seconds @ 24 fps
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = str(frames_dir / "frame_")

        # 6 sequential 2-second (48-frame) segments
        seg = 2 * fps
        animate_idle(fridge, start_frame=1, duration=seg - 1, intensity=1.0)
        animate_walk(fridge, start_frame=1 + seg, duration=seg - 1, intensity=1.0)
        animate_jump(fridge, start_frame=1 + seg * 2, duration=seg - 1, intensity=1.0)
        animate_talk(fridge, start_frame=1 + seg * 3, duration=seg - 1, intensity=1.0)
        animate_shock(fridge, start_frame=1 + seg * 4, duration=seg - 1, intensity=1.0)
        animate_panic(fridge, start_frame=1 + seg * 5, duration=seg - 1, intensity=1.0)

        t0 = time.perf_counter()
        bpy.ops.render.render(animation=True)
        render_elapsed = round(time.perf_counter() - t0, 3)

        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise RuntimeError("ffmpeg executable not found on PATH to encode MP4.")

        staged_mp4 = frames_dir / "animation_demo.mp4"
        cmd = [
            ffmpeg_bin,
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(frames_dir / "frame_%04d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(staged_mp4),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {proc.stderr.strip()}")
        shutil.move(str(staged_mp4), str(resolved_out))

    return {
        "output_path": str(resolved_out),
        "resolution": [540, 960],
        "fps": fps,
        "frames": 12 * fps,
        "engine": scene.render.engine,
        "samples": samples,
        "render_time_seconds": render_elapsed,
    }


if __name__ == "__main__":
    info = render_animation_demo()
    print(f"ANIMATION_DEMO_RESULT={info}")
