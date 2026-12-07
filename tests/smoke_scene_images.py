"""Real six-scene ComfyUI smoke test using an explicitly labeled approved test fixture."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.images.scene_images import SceneImageError, generate_scene_images  # noqa: E402

APPROVED_TEST_FIXTURE = {
    "title": "[TEST FIXTURE] What If the Moon Suddenly Disappeared?",
    "hook": "Imagine Earth without the Moon.",
    "target_duration": 45,
    "scenes": [
        {
            "scene_id": 1,
            "narration": "Imagine Earth without the Moon. Nights across our planet would suddenly grow much darker.",
            "image_prompt": "cinematic 3D scientific visualization, dark night sky over Earth's oceans with no moon, crisp starlight, dramatic space and Earth lighting, high-detail realistic textures, 9:16 vertical composition",
        },
        {
            "scene_id": 2,
            "narration": "Without lunar gravity, ocean tides would shrink to about one third of their current height.",
            "image_prompt": "cinematic 3D scientific visualization, calm receding ocean tides along a rugged coastline at night, dramatic space and Earth lighting, high-detail realistic textures, 9:16 vertical composition",
        },
        {
            "scene_id": 3,
            "narration": "Many nocturnal animals and marine species rely on moonlight and tides for survival.",
            "image_prompt": "cinematic 3D scientific visualization, nocturnal forest wildlife and glowing bioluminescent marine life under dark starlight, dramatic lighting, high-detail realistic textures, 9:16 vertical composition",
        },
        {
            "scene_id": 4,
            "narration": "Over millions of years, Earth's axial tilt would wobble dramatically without the Moon.",
            "image_prompt": "cinematic 3D scientific visualization, Earth in deep space with glowing axial tilt axis line wobbling, distant sun, dramatic space lighting, high-detail realistic textures, 9:16 vertical composition",
        },
        {
            "scene_id": 5,
            "narration": "Large shifts in axial tilt would trigger extreme and unpredictable changes in seasons.",
            "image_prompt": "cinematic 3D scientific visualization, Earth from orbit showing extreme swirling storm systems and shifting ice caps, dramatic space lighting, high-detail realistic textures, 9:16 vertical composition",
        },
        {
            "scene_id": 6,
            "narration": "Without lunar tidal friction, Earth's day length would also stop gradually lengthening.",
            "image_prompt": "cinematic 3D scientific visualization, rotating Earth from low orbit with sunlit horizon and star trails, dramatic space lighting, high-detail realistic textures, 9:16 vertical composition",
        },
    ],
    "review": {
        "status": "approved",
        "notes": "Explicitly approved synthetic test fixture for scene_images smoke test.",
        "rejection_reason": "",
    },
}


def main() -> int:
    with tempfile.TemporaryDirectory() as tmpdir:
        fixture_path = Path(tmpdir) / "approved_moon_test_fixture.json"
        fixture_path.write_text(
            json.dumps(APPROVED_TEST_FIXTURE, indent=2),
            encoding="utf-8",
        )
        try:
            manifest = generate_scene_images(
                fixture_path,
                output_root=PROJECT_ROOT / "outputs" / "images",
                script_id="smoke_moon_fixture",
            )
        except SceneImageError as exc:
            print(f"[FAIL] Scene image smoke test failed: {exc}", file=sys.stderr)
            return 1

    print("[OK] Six-scene image generation smoke test succeeded.")
    print(f"Total generation time: {manifest['total_generation_time']:.3f}s")
    print(f"Manifest path:         {manifest['manifest_path']}")
    print("Per-scene results:")
    for scene in manifest["scenes"]:
        print(
            f"  Scene {scene['scene_id']}: {scene['generation_time']:.3f}s "
            f"(seed={scene['seed']}, {scene['width']}x{scene['height']}) -> {scene['image_path']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
