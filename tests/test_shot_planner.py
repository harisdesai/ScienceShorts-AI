"""Deterministic unit tests for multi-shot visual planning."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.visuals import (  # noqa: E402
    CAMERA_MOVEMENTS,
    DEFAULT_NEGATIVE_PROMPT,
    SHOT_TYPES,
    ShotPlanError,
    ShotPlanner,
    compute_shot_count,
    edit_shot_manifest_file,
    format_sd15_prompt,
    split_scene_duration,
)


def _write_fixture(root: Path, *, status: str = "approved") -> tuple[Path, Path]:
    durations = [5.025, 6.65, 5.65, 5.425, 6.65, 5.65]
    script_scenes = []
    audio_scenes = []
    running = 0.0
    for idx, dur in enumerate(durations, start=1):
        script_scenes.append(
            {
                "scene_id": idx,
                "narration": f"Scene {idx} verified scientific narration.",
                "image_prompt": f"Earth physics scene {idx} with glowing trails, 9:16 vertical composition",
            }
        )
        audio_scenes.append(
            {
                "scene_id": idx,
                "audio_path": str(root / f"scene_{idx:02d}.wav"),
                "duration": dur,
                "start_time": round(running, 3),
                "end_time": round(running + dur, 3),
            }
        )
        running = round(running + dur, 3)

    script_path = root / "script.json"
    script_path.write_text(
        json.dumps({"title": "Test", "scenes": script_scenes, "review": {"status": status}}, indent=2),
        encoding="utf-8",
    )
    audio_manifest_path = root / "audio_manifest.json"
    audio_manifest_path.write_text(
        json.dumps({"script_id": "test_earth", "total_duration": running, "scenes": audio_scenes}),
        encoding="utf-8",
    )
    return script_path, audio_manifest_path


class TestShotPlanner(unittest.TestCase):
    def test_compute_shot_count_and_split_durations(self) -> None:
        self.assertEqual(compute_shot_count(5.025), 2)
        self.assertEqual(compute_shot_count(6.65), 2)
        self.assertEqual(compute_shot_count(9.5), 3)
        self.assertEqual(compute_shot_count(3.0), 1)

        slices = split_scene_duration(5.025, 0.0, 2)
        self.assertEqual(len(slices), 2)
        self.assertEqual(round(sum(s[0] for s in slices), 3), 5.025)
        self.assertEqual(slices[0][1], 0.0)
        self.assertEqual(slices[0][2], slices[1][1])
        self.assertEqual(slices[-1][2], 5.025)

    def test_plan_generates_10_to_14_varied_shots_and_preserves_script(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            script_path, audio_manifest_path = _write_fixture(root, status="approved")
            original_script = script_path.read_text(encoding="utf-8")

            # Existing single-image manifest remains untouched
            img_dir = root / "images" / "test_earth"
            img_dir.mkdir(parents=True, exist_ok=True)
            legacy_manifest = img_dir / "image_manifest.json"
            legacy_manifest.write_text('{"legacy": true}', encoding="utf-8")

            manifest = ShotPlanner().plan(
                script_path,
                audio_manifest_path,
                output_root=root / "images",
            )

            self.assertEqual(manifest["script_id"], "test_earth")
            self.assertTrue(10 <= manifest["total_shots"] <= 14)
            self.assertEqual(manifest["total_duration"], 35.05)

            shots = manifest["shots"]
            self.assertEqual([s["shot_id"] for s in shots], list(range(1, len(shots) + 1)))

            # Verify every shot is 2-4s, unique consecutive types/movements, no "glowing"
            for i, shot in enumerate(shots):
                self.assertTrue(2.0 <= shot["duration"] <= 4.0)
                self.assertIn(shot["shot_type"], SHOT_TYPES)
                self.assertIn(shot["camera_movement"], CAMERA_MOVEMENTS)
                self.assertNotIn("glowing", shot["image_prompt"].lower())
                self.assertTrue(shot["negative_prompt"])
                if i > 0:
                    self.assertNotEqual(shot["shot_type"], shots[i - 1]["shot_type"])
                    self.assertNotEqual(shot["camera_movement"], shots[i - 1]["camera_movement"])

            # Verify sum of shot durations per scene == parent scene duration
            audio_data = json.loads(audio_manifest_path.read_text(encoding="utf-8"))
            for a_scene in audio_data["scenes"]:
                sid = a_scene["scene_id"]
                scene_shots = [s for s in shots if s["scene_id"] == sid]
                self.assertEqual(round(sum(s["duration"] for s in scene_shots), 3), a_scene["duration"])

            self.assertTrue((img_dir / "shot_manifest.json").exists())
            self.assertEqual(legacy_manifest.read_text(encoding="utf-8"), '{"legacy": true}')
            self.assertEqual(script_path.read_text(encoding="utf-8"), original_script)

    def test_rejects_unapproved_script_and_preserves_previous_shot_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            script_path, audio_manifest_path = _write_fixture(root, status="pending_review")
            img_dir = root / "images" / "test_earth"
            img_dir.mkdir(parents=True, exist_ok=True)
            prev = img_dir / "shot_manifest.json"
            prev.write_text('{"previous": "good"}', encoding="utf-8")

            with self.assertRaises(ShotPlanError):
                ShotPlanner().plan(script_path, audio_manifest_path, output_root=root / "images")

            self.assertEqual(prev.read_text(encoding="utf-8"), '{"previous": "good"}')

    def test_sd15_prompt_formatting_negative_prompt_and_manual_edit(self) -> None:
        prompt = format_sd15_prompt("Full blue Earth against black space", shot_type="wide_shot")
        self.assertTrue(prompt.startswith("Full blue Earth against black space, wide shot,"))
        self.assertIn("cinematic science documentary style", prompt)
        for term in ("distorted planet", "duplicate planets", "text", "watermark", "excessive glow", "blurry"):
            self.assertIn(term, DEFAULT_NEGATIVE_PROMPT)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            script_path, audio_manifest_path = _write_fixture(root, status="approved")
            manifest = ShotPlanner().plan(script_path, audio_manifest_path, output_root=root / "images")
            manifest_path = Path(manifest["manifest_path"])

            # Verify narration was NOT copied into generated shot prompts
            self.assertNotIn("verified scientific narration", manifest["shots"][0]["image_prompt"])

            orig_shot1 = dict(manifest["shots"][0])
            updated = edit_shot_manifest_file(
                manifest_path,
                {
                    1: {
                        "subject": "Full blue Earth against black space",
                        "negative_prompt": DEFAULT_NEGATIVE_PROMPT,
                    },
                    2: {
                        "image_prompt": "Close-up of Earth's curved horizon and atmosphere, realistic lighting",
                    },
                },
            )
            self.assertTrue(updated["shots"][0]["image_prompt"].startswith("Full blue Earth against black space"))
            self.assertEqual(updated["shots"][0]["duration"], orig_shot1["duration"])
            self.assertEqual(updated["shots"][0]["start_time"], orig_shot1["start_time"])
            self.assertEqual(updated["shots"][0]["end_time"], orig_shot1["end_time"])
            self.assertEqual(updated["shots"][0]["camera_movement"], orig_shot1["camera_movement"])

            # Invalid shot_id leaves file intact
            snapshot = manifest_path.read_text(encoding="utf-8")
            with self.assertRaises(ShotPlanError):
                edit_shot_manifest_file(manifest_path, {999: {"subject": "Invalid"}})
            self.assertEqual(manifest_path.read_text(encoding="utf-8"), snapshot)


if __name__ == "__main__":
    unittest.main()
