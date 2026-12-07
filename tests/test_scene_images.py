"""Deterministic unit tests for scene-level image generation."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.images.comfyui_client import ComfyUIExecutionError  # noqa: E402
from src.images.generator import ImageResult  # noqa: E402
from src.images.scene_images import SceneImageError, generate_scene_images  # noqa: E402


def _make_script(status: str = "approved", scene_count: int = 3) -> dict:
    return {
        "title": "Test Science Short",
        "hook": "Hook line.",
        "target_duration": 45,
        "scenes": [
            {
                "scene_id": idx,
                "estimated_duration": 7.5,
                "narration": f"Narration for scene {idx}.",
                "fact_ids": ["F1"],
                "image_prompt": f"Detailed cosmic scene {idx}, 9:16 vertical",
                "animation": "slow_zoom_in",
            }
            for idx in range(1, scene_count + 1)
        ],
        "review": {
            "status": status,
            "notes": "",
            "rejection_reason": "Needs work" if status == "rejected" else "",
        },
    }


class _MockImageGenerator:
    def __init__(
        self,
        *,
        fail_on_call: int | None = None,
        marker: bytes = b"PNG_V1",
    ) -> None:
        self.fail_on_call = fail_on_call
        self.marker = marker
        self.calls: list[dict[str, object]] = []

    def generate(
        self,
        positive_prompt: str,
        *,
        output_path: Path | str | None = None,
        seed: int | None = None,
    ) -> ImageResult:
        call_idx = len(self.calls) + 1
        self.calls.append(
            {"prompt": positive_prompt, "output_path": str(output_path), "seed": seed}
        )
        if self.fail_on_call is not None and call_idx == self.fail_on_call:
            raise ComfyUIExecutionError(f"Simulated ComfyUI failure on scene {call_idx}")

        out = Path(output_path)  # type: ignore[arg-type]
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(self.marker + f"_{call_idx}".encode("ascii"))
        return ImageResult(
            output_path=out,
            seed=int(seed or 0),
            width=512,
            height=896,
            generation_time=1.25 * call_idx,
        )


class TestSceneImages(unittest.TestCase):
    def test_rejects_unapproved_scripts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            for status in ("pending_review", "rejected"):
                script_path = Path(tmpdir) / f"{status}.json"
                script_path.write_text(json.dumps(_make_script(status=status)), encoding="utf-8")

                mock_gen = _MockImageGenerator()
                with self.assertRaises(SceneImageError) as ctx:
                    generate_scene_images(
                        script_path,
                        generator=mock_gen,  # type: ignore[arg-type]
                        output_root=Path(tmpdir) / "images",
                    )
                self.assertIn("not approved", str(ctx.exception))
                self.assertEqual(mock_gen.calls, [])

    def test_manifest_generation_and_preserves_script(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            script_path = Path(tmpdir) / "approved_short.json"
            original_text = json.dumps(_make_script(status="approved", scene_count=3), indent=2)
            script_path.write_text(original_text, encoding="utf-8")

            mock_gen = _MockImageGenerator()
            output_root = Path(tmpdir) / "images"
            manifest = generate_scene_images(
                script_path,
                generator=mock_gen,  # type: ignore[arg-type]
                output_root=output_root,
            )

            self.assertEqual(len(mock_gen.calls), 3)
            self.assertEqual(manifest["script_id"], "approved_short")
            self.assertEqual(manifest["total_generation_time"], 7.5)  # 1.25 + 2.5 + 3.75
            self.assertEqual(len(manifest["scenes"]), 3)

            for idx, scene in enumerate(manifest["scenes"], start=1):
                self.assertEqual(scene["scene_id"], idx)
                expected_path = output_root / "approved_short" / f"scene_{idx:02d}.png"
                self.assertEqual(scene["image_path"], str(expected_path))
                self.assertTrue(expected_path.exists())
                self.assertEqual(scene["width"], 512)
                self.assertEqual(scene["height"], 896)
                self.assertIn(f"cosmic scene {idx}", scene["prompt"])

            manifest_path = output_root / "approved_short" / "image_manifest.json"
            self.assertTrue(manifest_path.exists())
            self.assertEqual(script_path.read_text(encoding="utf-8"), original_text)

    def test_seed_reproducibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            script_path = Path(tmpdir) / "moon_short.json"
            script_path.write_text(json.dumps(_make_script(status="approved", scene_count=3)), encoding="utf-8")

            gen1 = _MockImageGenerator()
            gen2 = _MockImageGenerator()
            m1 = generate_scene_images(script_path, generator=gen1, output_root=Path(tmpdir) / "out1")  # type: ignore[arg-type]
            m2 = generate_scene_images(script_path, generator=gen2, output_root=Path(tmpdir) / "out2")  # type: ignore[arg-type]

            seeds1 = [s["seed"] for s in m1["scenes"]]
            seeds2 = [s["seed"] for s in m2["scenes"]]
            self.assertEqual(seeds1, seeds2)
            self.assertEqual(len(set(seeds1)), 3)

    def test_partial_failure_does_not_overwrite_previous_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            script_path = Path(tmpdir) / "moon_short.json"
            script_path.write_text(json.dumps(_make_script(status="approved", scene_count=3)), encoding="utf-8")
            output_root = Path(tmpdir) / "images"

            # First run succeeds
            ok_gen = _MockImageGenerator(marker=b"GOOD_V1")
            first_manifest = generate_scene_images(
                script_path,
                generator=ok_gen,  # type: ignore[arg-type]
                output_root=output_root,
            )
            manifest_file = Path(first_manifest["manifest_path"])
            original_manifest_text = manifest_file.read_text(encoding="utf-8")
            scene1_path = Path(first_manifest["scenes"][0]["image_path"])
            self.assertEqual(scene1_path.read_bytes(), b"GOOD_V1_1")

            # Second run fails on scene 3
            failing_gen = _MockImageGenerator(fail_on_call=3, marker=b"BAD_V2")
            with self.assertRaises(SceneImageError) as ctx:
                generate_scene_images(
                    script_path,
                    generator=failing_gen,  # type: ignore[arg-type]
                    output_root=output_root,
                )
            self.assertIn("Simulated ComfyUI failure on scene 3", str(ctx.exception))

            # Previously successful files and manifest remain intact
            self.assertEqual(scene1_path.read_bytes(), b"GOOD_V1_1")
            self.assertEqual(manifest_file.read_text(encoding="utf-8"), original_manifest_text)


if __name__ == "__main__":
    unittest.main()
