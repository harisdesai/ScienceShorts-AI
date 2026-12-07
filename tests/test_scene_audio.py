"""Deterministic unit tests for scene-level audio generation."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.tts.engine import TTSGenerationError, TTSResult  # noqa: E402
from src.tts.scene_audio import SceneAudioError, generate_scene_audio  # noqa: E402


def _make_script(status: str = "approved", scene_count: int = 3) -> dict:
    return {
        "title": "Test Science Short",
        "hook": "Hook line.",
        "target_duration": 45,
        "scenes": [
            {
                "scene_id": idx,
                "estimated_duration": 10.0,
                "narration": f"Narration for scene {idx}.",
                "fact_ids": ["F1"],
                "image_prompt": f"Scene {idx} prompt.",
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


class _MockTTS:
    def __init__(self, durations: list[float], fail_on_call: int | None = None) -> None:
        self.durations = durations
        self.fail_on_call = fail_on_call
        self.calls: list[dict[str, object]] = []
        self.released = False

    def synthesize(
        self,
        text: str,
        output_path: Path | str,
        *,
        voice: str | None = None,
        speed: float | None = None,
    ) -> TTSResult:
        call_idx = len(self.calls) + 1
        self.calls.append({"text": text, "output_path": str(output_path), "voice": voice, "speed": speed})
        if self.fail_on_call is not None and call_idx == self.fail_on_call:
            raise TTSGenerationError(f"Simulated failure on scene {call_idx}")

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"RIFFmockwav")
        dur = self.durations[call_idx - 1]
        return TTSResult(
            output_path=out,
            duration_seconds=dur,
            sample_rate=24000,
            voice=voice or "am_adam",
        )

    def release(self) -> None:
        self.released = True


class TestSceneAudio(unittest.TestCase):
    def test_rejects_unapproved_scripts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            for status in ("pending_review", "rejected"):
                script_path = Path(tmpdir) / f"{status}.json"
                script_path.write_text(json.dumps(_make_script(status=status)), encoding="utf-8")

                mock_tts = _MockTTS([5.0, 5.0, 5.0])
                with self.assertRaises(SceneAudioError) as ctx:
                    generate_scene_audio(script_path, tts=mock_tts, output_root=Path(tmpdir) / "audio")
                self.assertIn("not approved", str(ctx.exception))
                self.assertEqual(mock_tts.calls, [])

    def test_sequential_generation_timestamps_manifest_and_preserves_script(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            script_path = Path(tmpdir) / "approved_short.json"
            original_text = json.dumps(_make_script(status="approved", scene_count=3), indent=2)
            script_path.write_text(original_text, encoding="utf-8")

            mock_tts = _MockTTS([12.5, 14.25, 13.75])  # total = 40.5s (within 30-60s)
            output_root = Path(tmpdir) / "audio"

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                manifest = generate_scene_audio(
                    script_path,
                    tts=mock_tts,  # type: ignore[arg-type]
                    output_root=output_root,
                )

            self.assertEqual(caught, [])
            self.assertTrue(mock_tts.released)
            self.assertEqual(len(mock_tts.calls), 3)
            self.assertEqual(manifest["script_id"], "approved_short")
            self.assertEqual(manifest["voice"], "am_adam")
            self.assertEqual(manifest["sample_rate"], 24000)
            self.assertEqual(manifest["total_duration"], 40.5)
            self.assertEqual(manifest["warnings"], [])

            scenes = manifest["scenes"]
            self.assertEqual([s["scene_id"] for s in scenes], [1, 2, 3])
            self.assertEqual(scenes[0]["start_time"], 0.0)
            self.assertEqual(scenes[0]["end_time"], 12.5)
            self.assertEqual(scenes[1]["start_time"], 12.5)
            self.assertEqual(scenes[1]["end_time"], 26.75)
            self.assertEqual(scenes[2]["start_time"], 26.75)
            self.assertEqual(scenes[2]["end_time"], 40.5)

            manifest_file = output_root / "approved_short" / "audio_manifest.json"
            self.assertTrue(manifest_file.exists())
            for s in scenes:
                self.assertTrue(Path(s["audio_path"]).exists())

            # Original script JSON must remain untouched
            self.assertEqual(script_path.read_text(encoding="utf-8"), original_text)

    def test_warns_when_total_duration_outside_30_to_60s(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            script_path = Path(tmpdir) / "short_test.json"
            script_path.write_text(json.dumps(_make_script(status="approved", scene_count=2)), encoding="utf-8")

            mock_tts = _MockTTS([4.0, 5.0])  # total = 9.0s < 30s
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                manifest = generate_scene_audio(
                    script_path,
                    tts=mock_tts,  # type: ignore[arg-type]
                    output_root=Path(tmpdir) / "audio",
                )

            self.assertEqual(len(caught), 1)
            self.assertEqual(len(manifest["warnings"]), 1)
            self.assertIn("outside the 30-60s", manifest["warnings"][0])

    def test_partial_failure_cleans_up_and_omits_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            script_path = Path(tmpdir) / "failing_short.json"
            script_path.write_text(json.dumps(_make_script(status="approved", scene_count=3)), encoding="utf-8")

            mock_tts = _MockTTS([5.0, 5.0, 5.0], fail_on_call=3)
            output_root = Path(tmpdir) / "audio"

            with self.assertRaises(SceneAudioError) as ctx:
                generate_scene_audio(
                    script_path,
                    tts=mock_tts,  # type: ignore[arg-type]
                    output_root=output_root,
                )

            self.assertIn("Simulated failure on scene 3", str(ctx.exception))
            self.assertTrue(mock_tts.released)

            script_audio_dir = output_root / "failing_short"
            self.assertFalse((script_audio_dir / "audio_manifest.json").exists())
            self.assertEqual(list(script_audio_dir.glob("scene_*.wav")), [])


if __name__ == "__main__":
    unittest.main()
