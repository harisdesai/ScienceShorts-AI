"""Deterministic unit tests for scene-level transcription and mismatch detection."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.subtitles import (  # noqa: E402
    SceneTranscriptionError,
    TranscriptionError,
    TranscriptionResult,
    WordTimestamp,
    transcribe_scenes,
)


class _MockTranscriber:
    model_size = "base.en"
    language = "en"

    def __init__(self, results: list[TranscriptionResult], fail_on_call: int | None = None) -> None:
        self.results = results
        self.fail_on_call = fail_on_call
        self.calls: list[str] = []
        self.released = False

    def transcribe(self, audio_path: Path | str) -> TranscriptionResult:
        idx = len(self.calls)
        self.calls.append(str(audio_path))
        if self.fail_on_call is not None and (idx + 1) == self.fail_on_call:
            raise TranscriptionError(f"Simulated error on scene {idx + 1}")
        return self.results[idx]

    def release(self) -> None:
        self.released = True


def _setup_fixture(root: Path) -> tuple[Path, Path]:
    audio_dir = root / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    wav1 = audio_dir / "scene_01.wav"
    wav2 = audio_dir / "scene_02.wav"
    wav1.write_bytes(b"RIFF1")
    wav2.write_bytes(b"RIFF2")

    script_path = root / "script.json"
    script_path.write_text(
        json.dumps(
            {
                "scenes": [
                    {"scene_id": 1, "narration": "Hello world."},
                    {"scene_id": 2, "narration": "Ocean tides shrink."},
                ]
            }
        ),
        encoding="utf-8",
    )

    manifest_path = audio_dir / "audio_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "script_id": "test_short",
                "script_path": str(script_path),
                "total_duration": 10.0,
                "scenes": [
                    {
                        "scene_id": 1,
                        "audio_path": str(wav1),
                        "duration": 4.0,
                        "start_time": 0.0,
                        "end_time": 4.0,
                    },
                    {
                        "scene_id": 2,
                        "audio_path": str(wav2),
                        "duration": 6.0,
                        "start_time": 4.0,
                        "end_time": 10.0,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    return manifest_path, script_path


class TestSceneTranscription(unittest.TestCase):
    def test_global_timestamps_and_mismatch_flagging(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            manifest_path, script_path = _setup_fixture(root)

            # Scene 1 matches; Scene 2 has a transcription mismatch ("times" vs "tides")
            mock_t = _MockTranscriber(
                [
                    TranscriptionResult(
                        text="Hello world.",
                        words=(
                            WordTimestamp("Hello", 0.2, 0.6, 0.99),
                            WordTimestamp("world.", 0.7, 1.2, 0.98),
                        ),
                        language="en",
                    ),
                    TranscriptionResult(
                        text="Ocean times shrink.",
                        words=(
                            WordTimestamp("Ocean", 0.1, 0.5, 0.95),
                            WordTimestamp("times", 0.6, 1.0, 0.80),
                            WordTimestamp("shrink.", 1.1, 1.6, 0.94),
                        ),
                        language="en",
                    ),
                ]
            )

            sub_root = root / "subtitles"
            result = transcribe_scenes(
                manifest_path,
                script_path=script_path,
                transcriber=mock_t,  # type: ignore[arg-type]
                output_root=sub_root,
            )

            self.assertTrue(mock_t.released)
            self.assertEqual(result["total_words"], 5)
            self.assertEqual(result["mismatched_scenes"], [2])
            self.assertTrue(result["needs_review"])

            s2 = result["scenes"][1]
            # Transcribed words must NOT be silently replaced
            self.assertEqual(s2["transcribed_text"], "Ocean times shrink.")
            self.assertEqual(s2["words"][0]["global_start"], 4.1)
            self.assertEqual(s2["words"][0]["global_end"], 4.5)
            self.assertEqual(s2["words"][2]["global_end"], 5.6)

            out_file = sub_root / "test_short" / "transcription_manifest.json"
            self.assertTrue(out_file.exists())

    def test_rejects_timestamp_exceeding_scene_duration(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            manifest_path, script_path = _setup_fixture(root)

            mock_t = _MockTranscriber(
                [
                    TranscriptionResult(
                        text="Hello world.",
                        words=(WordTimestamp("Hello", 0.2, 5.5, 0.9),),  # > 4.0 + 0.5
                        language="en",
                    )
                ]
            )
            with self.assertRaises(SceneTranscriptionError) as ctx:
                transcribe_scenes(
                    manifest_path,
                    script_path=script_path,
                    transcriber=mock_t,  # type: ignore[arg-type]
                    output_root=root / "subtitles",
                )
            self.assertIn("exceeds scene duration", str(ctx.exception))
            self.assertTrue(mock_t.released)

    def test_preserves_previous_manifest_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            manifest_path, script_path = _setup_fixture(root)
            sub_root = root / "subtitles"

            good_dir = sub_root / "test_short"
            good_dir.mkdir(parents=True, exist_ok=True)
            good_manifest = good_dir / "transcription_manifest.json"
            good_manifest.write_text('{"previous": "good"}', encoding="utf-8")

            failing_t = _MockTranscriber(
                [
                    TranscriptionResult(
                        text="Hello world.",
                        words=(WordTimestamp("Hello", 0.2, 0.6, 0.99),),
                        language="en",
                    )
                ],
                fail_on_call=2,
            )

            with self.assertRaises(SceneTranscriptionError):
                transcribe_scenes(
                    manifest_path,
                    script_path=script_path,
                    transcriber=failing_t,  # type: ignore[arg-type]
                    output_root=sub_root,
                )

            self.assertTrue(failing_t.released)
            self.assertEqual(good_manifest.read_text(encoding="utf-8"), '{"previous": "good"}')

    def test_normalizes_number_words_digits_and_uk_us_spellings(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            manifest_path, script_path = _setup_fixture(root)
            script_path.write_text(
                json.dumps(
                    {
                        "scenes": [
                            {
                                "scene_id": 1,
                                "narration": "Sunlight takes 8 minutes and 20 seconds traveling 1,670 kilometers.",
                            },
                            {
                                "scene_id": 2,
                                "narration": "Earth keeps moving in space.",
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )

            mock_t = _MockTranscriber(
                [
                    TranscriptionResult(
                        text="Sunlight takes eight minutes and twenty seconds travelling 1670 kilometres.",
                        words=(
                            WordTimestamp("Sunlight", 0.1, 0.5, 0.99),
                            WordTimestamp("eight", 0.6, 0.9, 0.97),
                        ),
                        language="en",
                    ),
                    TranscriptionResult(
                        text="Earth keeps spinning in space.",  # Genuine mismatch: spinning vs moving
                        words=(
                            WordTimestamp("Earth", 0.1, 0.4, 0.99),
                            WordTimestamp("spinning", 0.5, 0.9, 0.96),
                        ),
                        language="en",
                    ),
                ]
            )

            result = transcribe_scenes(
                manifest_path,
                script_path=script_path,
                transcriber=mock_t,  # type: ignore[arg-type]
                output_root=root / "subtitles",
            )

            s1, s2 = result["scenes"]
            self.assertFalse(s1["has_mismatch"])
            self.assertEqual(s1["word_match_ratio"], 1.0)
            # Original text and word timestamps must be preserved verbatim
            self.assertIn("eight", s1["transcribed_text"])
            self.assertIn("travelling", s1["transcribed_text"])
            self.assertEqual(s1["words"][1]["word"], "eight")
            self.assertEqual(s1["words"][1]["global_start"], 0.6)

            # Genuine mismatch in scene 2 is still flagged
            self.assertTrue(s2["has_mismatch"])
            self.assertEqual(result["mismatched_scenes"], [2])


if __name__ == "__main__":
    unittest.main()
