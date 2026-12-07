"""Real six-scene Faster Whisper smoke test using existing smoke_moon_fixture audio."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.subtitles import SceneTranscriptionError, transcribe_scenes  # noqa: E402
from tests.smoke_scene_audio import APPROVED_TEST_FIXTURE  # noqa: E402


def main() -> int:
    audio_manifest_path = (
        PROJECT_ROOT / "outputs" / "audio" / "smoke_moon_fixture" / "audio_manifest.json"
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        fixture_script = Path(tmpdir) / "approved_moon_test_fixture.json"
        fixture_script.write_text(json.dumps(APPROVED_TEST_FIXTURE), encoding="utf-8")
        try:
            manifest = transcribe_scenes(
                audio_manifest_path,
                script_path=fixture_script,
                output_root=PROJECT_ROOT / "outputs" / "subtitles",
            )
        except SceneTranscriptionError as exc:
            print(f"[FAIL] Scene transcription smoke test failed: {exc}", file=sys.stderr)
            return 1

    print("[OK] Six-scene Faster Whisper transcription smoke test succeeded.")
    print(f"Processing time:   {manifest['processing_time']:.3f}s")
    print(f"Total words:       {manifest['total_words']}")
    print(f"Mismatched scenes: {manifest['mismatched_scenes']}")
    print(f"Needs review:      {manifest['needs_review']}")
    print(f"Output path:       {manifest['manifest_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
