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
from src.subtitles.caption_generator import CaptionError, generate_captions  # noqa: E402
from src.subtitles.scene_transcription import (  # noqa: E402
    has_valid_transcription_review,
    resolve_transcription_review,
    update_caption_words,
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

    def test_transcription_review_resolution_and_stale_approval_safeguards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio_dir = root / "audio" / "saturn_test"
            audio_dir.mkdir(parents=True, exist_ok=True)
            wav = audio_dir / "scene_01.wav"
            wav.write_bytes(b"RIFF")

            audio_manifest = {
                "script_id": "saturn_test",
                "total_duration": 2.0,
                "scenes": [
                    {
                        "scene_id": 1,
                        "audio_path": str(wav),
                        "duration": 2.0,
                        "start_time": 0.0,
                        "end_time": 2.0,
                    }
                ],
            }
            audio_manifest_path = audio_dir / "audio_manifest.json"
            audio_manifest_path.write_text(json.dumps(audio_manifest), encoding="utf-8")

            script_path = root / "saturn_test.json"
            script_path.write_text(
                json.dumps(
                    {
                        "scenes": [
                            {
                                "scene_id": 1,
                                "narration": "Saturn's Roche limit shreds moons.",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            mock_t = _MockTranscriber(
                [
                    TranscriptionResult(
                        text="Saturn's roach limit shreds moons.",
                        words=(
                            WordTimestamp("Saturn's", 0.1, 0.5, 0.98),
                            WordTimestamp("roach", 0.6, 0.9, 0.81),
                            WordTimestamp("limit", 1.0, 1.3, 0.96),
                            WordTimestamp("shreds", 1.4, 1.7, 0.97),
                            WordTimestamp("moons.", 1.75, 1.95, 0.99),
                        ),
                        language="en",
                    )
                ]
            )
            result = transcribe_scenes(
                audio_manifest_path,
                script_path=script_path,
                transcriber=mock_t,  # type: ignore[arg-type]
                output_root=root / "subtitles",
            )
            t_manifest_path = Path(result["manifest_path"])

            # Unresolved mismatch is blocked by default
            self.assertFalse(has_valid_transcription_review(result))
            with self.assertRaises(CaptionError):
                generate_captions(t_manifest_path, output_root=root / "subtitles")

            # Missing confirmation or notes must be rejected
            with self.assertRaises(SceneTranscriptionError):
                resolve_transcription_review(
                    t_manifest_path, notes="Looks ok", confirmed=False
                )
            with self.assertRaises(SceneTranscriptionError):
                resolve_transcription_review(
                    t_manifest_path, notes="   ", confirmed=True
                )

            # Correct caption words while preserving timestamps and original transcription
            updated = update_caption_words(
                t_manifest_path,
                scene_id=1,
                updated_words=["Saturn's", "Roche", "limit", "shreds", "moons."],
            )
            scene = updated["scenes"][0]
            self.assertEqual(scene["transcribed_text"], "Saturn's roach limit shreds moons.")
            self.assertEqual(scene["words"][1]["word"], "Roche")
            self.assertEqual(scene["words"][1]["start"], 0.6)
            self.assertEqual(scene["words"][1]["global_start"], 0.6)
            self.assertEqual(
                scene["original_words"],
                ["Saturn's", "roach", "limit", "shreds", "moons."],
            )
            # Editing words alone does not auto-resolve the mismatch
            self.assertFalse(has_valid_transcription_review(updated))

            # Explicit confirmation + notes resolves the mismatch for matching hashes
            resolved = resolve_transcription_review(
                t_manifest_path,
                notes="Verified audio pronunciation of Roche limit.",
                confirmed=True,
                audio_manifest_path=audio_manifest_path,
            )
            self.assertTrue(
                has_valid_transcription_review(
                    resolved, audio_manifest_path=audio_manifest_path
                )
            )
            cap_res = generate_captions(
                t_manifest_path,
                output_root=root / "subtitles",
                allow_mismatches=False,
            )
            self.assertTrue(Path(cap_res["output_path"]).exists())

            # Stale approval: mutating transcription words invalidates resolution
            tampered = json.loads(t_manifest_path.read_text(encoding="utf-8"))
            tampered["scenes"][0]["words"][1]["word"] = "other"
            self.assertFalse(
                has_valid_transcription_review(
                    tampered, audio_manifest_path=audio_manifest_path
                )
            )

            # Stale approval: mutating audio manifest invalidates resolution
            audio_manifest["total_duration"] = 2.5
            audio_manifest_path.write_text(json.dumps(audio_manifest), encoding="utf-8")
            self.assertFalse(
                has_valid_transcription_review(
                    resolved, audio_manifest_path=audio_manifest_path
                )
            )
            with self.assertRaises(CaptionError):
                generate_captions(
                    t_manifest_path,
                    output_root=root / "subtitles",
                    allow_mismatches=False,
                )


if __name__ == "__main__":
    unittest.main()
