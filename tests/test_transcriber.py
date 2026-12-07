"""Deterministic unit tests for WhisperTranscriber using mocked WhisperModel."""

from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.subtitles import TranscriptionError, WhisperTranscriber  # noqa: E402


class _FakeWord:
    def __init__(self, word: str, start: float, end: float, probability: float) -> None:
        self.word = word
        self.start = start
        self.end = end
        self.probability = probability


class _FakeSegment:
    def __init__(self, text: str, words: list[_FakeWord]) -> None:
        self.text = text
        self.words = words


class _FakeInfo:
    def __init__(self, language: str = "en") -> None:
        self.language = language


class _FakeWhisperModel:
    def __init__(self, segments: list[_FakeSegment]) -> None:
        self._segments = segments
        self.calls: list[dict[str, object]] = []

    def transcribe(self, audio: str, *, language: str, word_timestamps: bool):
        self.calls.append(
            {"audio": audio, "language": language, "word_timestamps": word_timestamps}
        )
        return iter(self._segments), _FakeInfo(language=language)


class TestWhisperTranscriber(unittest.TestCase):
    def test_defaults_and_invalid_configuration(self) -> None:
        t = WhisperTranscriber()
        self.assertEqual(t.model_size, "base.en")
        self.assertEqual(t.device, "cpu")
        self.assertEqual(t.compute_type, "int8")
        self.assertEqual(t.language, "en")
        self.assertTrue(t.word_timestamps)
        self.assertIsNone(t._model)

        with self.assertRaises(TranscriptionError):
            WhisperTranscriber(model_size=" ")
        with self.assertRaises(TranscriptionError):
            WhisperTranscriber(compute_type="")

    def test_lazy_load_reuse_extraction_and_release(self) -> None:
        segments = [
            _FakeSegment(
                "Imagine Earth",
                [_FakeWord(" Imagine", 0.1, 0.55, 0.98), _FakeWord(" Earth", 0.6, 1.05, 0.95)],
            ),
            _FakeSegment(
                "without the Moon.",
                [
                    _FakeWord(" without", 1.4, 1.8, 0.92),
                    _FakeWord(" the", 1.85, 2.0, 0.99),
                    _FakeWord(" Moon.", 2.05, 2.5, 0.97),
                ],
            ),
        ]
        fake_model = _FakeWhisperModel(segments)
        init_calls: list[dict[str, object]] = []

        def fake_whisper_ctor(model_size: str, *, device: str, compute_type: str):
            init_calls.append(
                {"model_size": model_size, "device": device, "compute_type": compute_type}
            )
            return fake_model

        fake_fw = types.SimpleNamespace(WhisperModel=fake_whisper_ctor)

        with patch.dict(sys.modules, {"faster_whisper": fake_fw}):
            t = WhisperTranscriber()
            with tempfile.TemporaryDirectory() as tmpdir:
                wav = Path(tmpdir) / "scene_01.wav"
                wav.write_bytes(b"RIFFwav")

                res1 = t.transcribe(wav)
                self.assertEqual(len(init_calls), 1)
                self.assertEqual(
                    init_calls[0],
                    {"model_size": "base.en", "device": "cpu", "compute_type": "int8"},
                )
                self.assertEqual(res1.text, "Imagine Earth without the Moon.")
                self.assertEqual(len(res1.words), 5)
                self.assertEqual(res1.words[0].word, "Imagine")
                self.assertEqual(res1.words[0].start, 0.1)
                self.assertEqual(res1.words[0].end, 0.55)
                self.assertEqual(res1.words[0].confidence, 0.98)

                # Reuse existing model on second call
                t.transcribe(wav)
                self.assertEqual(len(init_calls), 1)

                # Release clears model
                t.release()
                self.assertIsNone(t._model)

    def test_missing_file_invalid_timestamps_and_empty_words(self) -> None:
        t = WhisperTranscriber()
        with self.assertRaises(TranscriptionError):
            t.transcribe("nonexistent_audio.wav")

        bad_segments = [_FakeSegment("bad", [_FakeWord("bad", 2.0, 1.5, 0.5)])]
        fake_fw_bad = types.SimpleNamespace(
            WhisperModel=lambda *_a, **_kw: _FakeWhisperModel(bad_segments)
        )
        with patch.dict(sys.modules, {"faster_whisper": fake_fw_bad}):
            with tempfile.TemporaryDirectory() as tmpdir:
                wav = Path(tmpdir) / "bad.wav"
                wav.write_bytes(b"RIFFwav")
                with self.assertRaises(TranscriptionError) as ctx:
                    WhisperTranscriber().transcribe(wav)
                self.assertIn("Invalid word timestamp", str(ctx.exception))

        empty_fw = types.SimpleNamespace(WhisperModel=lambda *_a, **_kw: _FakeWhisperModel([]))
        with patch.dict(sys.modules, {"faster_whisper": empty_fw}):
            with tempfile.TemporaryDirectory() as tmpdir:
                wav = Path(tmpdir) / "empty.wav"
                wav.write_bytes(b"RIFFwav")
                with self.assertRaises(TranscriptionError):
                    WhisperTranscriber().transcribe(wav)


if __name__ == "__main__":
    unittest.main()
