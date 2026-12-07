"""Real FFmpeg video composition smoke test using existing smoke_moon_fixture manifests."""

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
    image_manifest = json.loads(image_manifest_path.read_text(encoding="utf-8"))
    if audio_manifest.get("script_id") != "smoke_moon_fixture" or image_manifest.get("script_id") != "smoke_moon_fixture":
        print("[FAIL] Manifest script_id mismatch for smoke_moon_fixture", file=sys.stderr)
        return 1

    composer = VideoComposer(output_root=PROJECT_ROOT / "outputs" / "videos")
    try:
        result = composer.compose(audio_manifest_path, image_manifest_path)
    except VideoCompositionError as exc:
        print(f"[FAIL] Video composition smoke test failed: {exc}", file=sys.stderr)
        return 1

    print("[OK] Video composition smoke test succeeded.")
    print(f"Encoding time: {result.encoding_time:.3f}s")
    print(f"Duration:      {result.duration:.3f}s")
    print(f"Resolution:    {result.width}x{result.height} @ {result.fps} FPS")
    print(f"Encoder:       {result.encoder}")
    print(f"File size:     {result.file_size_bytes} bytes")
    print(f"Output path:   {result.output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
