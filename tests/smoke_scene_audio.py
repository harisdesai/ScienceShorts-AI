"""Real CPU smoke test for scene-level audio generation using an approved test fixture."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.tts.scene_audio import SceneAudioError, generate_scene_audio  # noqa: E402

APPROVED_TEST_FIXTURE = {
    "title": "[TEST FIXTURE] What If the Moon Suddenly Disappeared?",
    "hook": "Imagine Earth without the Moon.",
    "target_duration": 45,
    "scenes": [
        {
            "scene_id": 1,
            "narration": "Imagine Earth without the Moon. Nights across our planet would suddenly grow much darker.",
        },
        {
            "scene_id": 2,
            "narration": "Without lunar gravity, ocean tides would shrink to about one third of their current height.",
        },
        {
            "scene_id": 3,
            "narration": "Many nocturnal animals and marine species rely on moonlight and tides for survival.",
        },
        {
            "scene_id": 4,
            "narration": "Over millions of years, Earth's axial tilt would wobble dramatically without the Moon.",
        },
        {
            "scene_id": 5,
            "narration": "Large shifts in axial tilt would trigger extreme and unpredictable changes in seasons.",
        },
        {
            "scene_id": 6,
            "narration": "Without lunar tidal friction, Earth's day length would also stop gradually lengthening.",
        },
    ],
    "review": {
        "status": "approved",
        "notes": "Explicitly approved synthetic test fixture for scene_audio smoke test.",
        "rejection_reason": "",
    },
}


def main() -> int:
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmpdir:
        fixture_path = Path(tmpdir) / "approved_moon_test_fixture.json"
        fixture_path.write_text(
            json.dumps(APPROVED_TEST_FIXTURE, indent=2),
            encoding="utf-8",
        )
        try:
            manifest = generate_scene_audio(
                fixture_path,
                output_root=PROJECT_ROOT / "outputs" / "audio",
                script_id="smoke_moon_fixture",
            )
        except SceneAudioError as exc:
            print(f"[FAIL] Scene audio smoke test failed: {exc}", file=sys.stderr)
            return 1

    elapsed = time.perf_counter() - start
    print("[OK] Scene audio smoke test succeeded.")
    print(f"Generation time: {elapsed:.2f}s")
    print(f"Total audio duration: {manifest['total_duration']:.3f}s")
    print(f"Manifest path: {manifest['manifest_path']}")
    if manifest["warnings"]:
        print(f"Warnings: {manifest['warnings']}")
    print("Per-scene durations:")
    for scene in manifest["scenes"]:
        print(
            f"  Scene {scene['scene_id']}: {scene['duration']:.3f}s "
            f"[{scene['start_time']:.3f}s - {scene['end_time']:.3f}s] -> {scene['audio_path']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
