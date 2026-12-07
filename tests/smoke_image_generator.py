"""Real local ComfyUI image generation smoke test."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.images import ComfyUIClient, ComfyUIError, ImageGenerator  # noqa: E402

PROMPT = (
    "cinematic coastal landscape at golden hour, dramatic ocean waves crashing against "
    "rugged cliffs, volumetric sunlight, high-detail photorealistic nature photography, "
    "9:16 vertical composition"
)


def main() -> int:
    output_path = PROJECT_ROOT / "outputs" / "images" / "smoke_coastal_landscape.png"
    client = ComfyUIClient(
        base_url="http://127.0.0.1:8188",
        request_timeout=15.0,
        poll_interval=0.5,
        generation_timeout=180.0,
    )
    generator = ImageGenerator(client=client, output_dir=PROJECT_ROOT / "outputs" / "images")

    try:
        result = generator.generate(
            positive_prompt=PROMPT,
            output_path=output_path,
        )
    except (ComfyUIError, ValueError) as exc:
        print(f"[FAIL] ComfyUI image generation smoke test failed: {exc}", file=sys.stderr)
        return 1

    print("[OK] ComfyUI image generation smoke test succeeded.")
    print(f"Generation time: {result.generation_time:.3f}s")
    print(f"Dimensions:      {result.width}x{result.height}")
    print(f"Seed:            {result.seed}")
    print(f"Output path:     {result.output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
