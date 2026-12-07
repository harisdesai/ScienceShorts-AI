"""Real FFmpeg animated video smoke test using existing smoke_moon_fixture assets."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.video import VideoComposer, VideoCompositionError  # noqa: E402


def main() -> int:
    audio_manifest_path = (
        PROJECT_ROOT / "outputs" / "audio" / "smoke_moon_fixture" / "audio_manifest.json"
    )
    image_manifest_path = (
        PROJECT_ROOT / "outputs" / "images" / "smoke_moon_fixture" / "image_manifest.json"
    )

    audio_manifest = json.loads(audio_manifest_path.read_text(encoding="utf-8"))
    expected_duration = float(audio_manifest["total_duration"])

    composer = VideoComposer(output_root=PROJECT_ROOT / "outputs" / "videos")
    try:
        result = composer.compose(
            audio_manifest_path,
            image_manifest_path,
            enable_animations=True,
            output_filename="smoke_moon_fixture_animated.mp4",
        )
    except VideoCompositionError as exc:
        print(f"[FAIL] Animated video smoke test failed: {exc}", file=sys.stderr)
        return 1

    drift = abs(result.duration - expected_duration)
    print("[OK] Animated video composition smoke test succeeded.")
    print(f"Rendering time:  {result.encoding_time:.3f}s")
    print(f"Encoder:         {result.encoder}")
    print(f"Video duration:  {result.duration:.3f}s (expected {expected_duration:.3f}s, drift {drift:.3f}s)")
    print(f"Resolution:      {result.width}x{result.height} @ {result.fps} FPS")
    print(f"File size:       {result.file_size_bytes} bytes")
    print(f"Output path:     {result.output_path}")
    print("Animation per scene:")
    for idx, anim in enumerate(result.scene_animations, start=1):
        print(f"  Scene {idx}: {anim}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
