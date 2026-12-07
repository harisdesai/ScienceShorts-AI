"""Real ComfyUI smoke test generating 12 shot images and a numbered contact sheet."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.images.shot_images import (  # noqa: E402
    ShotImageError,
    build_contact_sheet,
    generate_shot_images,
)

SCRIPT_ID = "what_if_earth_suddenly_stopped_rotating_20261207_145227"


def main() -> int:
    shot_manifest_path = PROJECT_ROOT / "outputs" / "images" / SCRIPT_ID / "shot_manifest.json"
    try:
        manifest = generate_shot_images(
            shot_manifest_path,
            output_root=PROJECT_ROOT / "outputs" / "images",
        )
        sheet_path = build_contact_sheet(manifest["manifest_path"], columns=4)
    except ShotImageError as exc:
        print(f"[FAIL] Multi-shot image generation failed: {exc}", file=sys.stderr)
        return 1

    print("[OK] Multi-shot image generation and contact sheet succeeded.")
    print(f"Generated:             {manifest['generated_count']} (reused: {manifest['reused_count']})")
    print(f"Total generation time: {manifest['total_generation_time']:.3f}s")
    print(f"Shot image manifest:   {manifest['manifest_path']}")
    print(f"Contact sheet path:    {sheet_path}")
    print("Per-shot results:")
    for shot in manifest["shots"]:
        print(
            f"  Shot {shot['shot_id']:2d} (scene {shot['scene_id']}): "
            f"{shot['generation_time']:.3f}s | seed={shot['seed']} | reused={shot['reused']} -> {shot['image_path']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
