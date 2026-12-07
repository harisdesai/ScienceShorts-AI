"""Scene-level image generation for approved science YouTube Shorts scripts."""

from __future__ import annotations

import json
import shutil
import tempfile
import zlib
from pathlib import Path
from typing import Any

from src.images.generator import ImageGenerator


class SceneImageError(Exception):
    """Raised when script validation or scene-level image generation fails."""


def _load_approved_script(script_path: Path) -> dict[str, Any]:
    if not script_path.exists():
        raise SceneImageError(f"Script file not found: {script_path}")

    try:
        script = json.loads(script_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SceneImageError(f"Failed to read script JSON {script_path}: {exc}") from exc

    if not isinstance(script, dict):
        raise SceneImageError(f"Script JSON must be an object: {script_path}")

    review = script.get("review")
    status = review.get("status") if isinstance(review, dict) else None
    if status != "approved":
        raise SceneImageError(
            f"Script {script_path.name} is not approved for image generation "
            f"(review.status={status!r})"
        )

    scenes = script.get("scenes")
    if not isinstance(scenes, list) or not scenes:
        raise SceneImageError(f"Script {script_path.name} has no scenes")

    return script


def compute_scene_seed(script_id: str, scene_id: int, base_seed: int | None = None) -> int:
    """Compute a deterministic, reproducible seed for a given script and scene ID."""
    anchor = zlib.crc32(script_id.encode("utf-8")) if base_seed is None else int(base_seed)
    return (anchor + int(scene_id)) & 0x7FFFFFFF


def generate_scene_images(
    script_path: Path | str,
    *,
    generator: ImageGenerator | None = None,
    output_root: Path | str = Path("outputs/images"),
    script_id: str | None = None,
    base_seed: int | None = None,
) -> dict[str, Any]:
    """Generate sequential SD 1.5 images and image_manifest.json for an approved script."""
    source_path = Path(script_path)
    script = _load_approved_script(source_path)

    resolved_id = (script_id or source_path.stem).strip()
    if not resolved_id:
        raise SceneImageError("Unable to resolve non-empty script_id")

    root_dir = Path(output_root)
    root_dir.mkdir(parents=True, exist_ok=True)
    final_dir = root_dir / resolved_id

    engine = generator or ImageGenerator(output_dir=root_dir)
    manifest_scenes: list[dict[str, Any]] = []
    staged_files: list[tuple[Path, Path]] = []
    total_generation_time = 0.0

    with tempfile.TemporaryDirectory(dir=root_dir, prefix=f".staging_{resolved_id}_") as tmp:
        staging_dir = Path(tmp)
        try:
            for idx, scene in enumerate(script["scenes"], start=1):
                if not isinstance(scene, dict):
                    raise SceneImageError(f"Scene {idx} must be a JSON object")

                scene_id = scene.get("scene_id", idx)
                if not isinstance(scene_id, int) or isinstance(scene_id, bool):
                    raise SceneImageError(f"Scene {idx} has invalid 'scene_id': {scene_id!r}")

                prompt = scene.get("image_prompt")
                if not isinstance(prompt, str) or not prompt.strip():
                    raise SceneImageError(f"Scene {scene_id} is missing non-empty 'image_prompt'")

                seed = compute_scene_seed(resolved_id, scene_id, base_seed=base_seed)
                filename = f"scene_{scene_id:02d}.png"
                staged_path = staging_dir / filename
                final_path = final_dir / filename

                result = engine.generate(
                    prompt.strip(),
                    output_path=staged_path,
                    seed=seed,
                )
                total_generation_time = round(total_generation_time + result.generation_time, 3)
                staged_files.append((result.output_path, final_path))

                manifest_scenes.append(
                    {
                        "scene_id": scene_id,
                        "image_path": str(final_path),
                        "prompt": prompt.strip(),
                        "seed": result.seed,
                        "width": result.width,
                        "height": result.height,
                        "generation_time": result.generation_time,
                    }
                )
        except Exception as exc:
            if isinstance(exc, SceneImageError):
                raise
            raise SceneImageError(
                f"Scene image generation failed after {len(staged_files)} scene(s): {exc}"
            ) from exc

        final_dir.mkdir(parents=True, exist_ok=True)
        for staged_path, final_path in staged_files:
            shutil.move(str(staged_path), str(final_path))

        manifest: dict[str, Any] = {
            "script_id": resolved_id,
            "script_path": str(source_path),
            "total_generation_time": total_generation_time,
            "scenes": manifest_scenes,
        }
        manifest_path = final_dir / "image_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        manifest["manifest_path"] = str(manifest_path)
        return manifest
