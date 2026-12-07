"""Real FFmpeg smoke test with animations, crossfade transitions, and burned ASS subtitles."""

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
    subtitles_path = (
        PROJECT_ROOT / "outputs" / "subtitles" / "smoke_moon_fixture" / "captions.ass"
    )

    audio_manifest = json.loads(audio_manifest_path.read_text(encoding="utf-8"))
    expected_duration = float(audio_manifest["total_duration"])

    composer = VideoComposer(output_root=PROJECT_ROOT / "outputs" / "videos")
    try:
        result = composer.compose(
            audio_manifest_path,
            image_manifest_path,
            enable_animations=True,
            enable_transitions=True,
            transition="crossfade",
            transition_duration=0.25,
            subtitles_path=subtitles_path,
            enable_subtitles=True,
            output_filename="smoke_moon_fixture_captioned.mp4",
        )
    except VideoCompositionError as exc:
        print(f"[FAIL] Captioned video smoke test failed: {exc}", file=sys.stderr)
        return 1

    drift = abs(result.duration - expected_duration)
    print("[OK] Captioned video composition smoke test succeeded.")
    print(f"Rendering time:    {result.encoding_time:.3f}s")
    print(f"Encoder:           {result.encoder}")
    print(f"Subtitles applied: {result.subtitles_applied}")
    print(f"Video duration:    {result.duration:.3f}s (expected {expected_duration:.3f}s, drift {drift:.3f}s)")
    print(f"Resolution:        {result.width}x{result.height} @ {result.fps} FPS")
    print(f"File size:         {result.file_size_bytes} bytes")
    print(f"Output path:       {result.output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
