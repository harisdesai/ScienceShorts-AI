"""Deterministic unit tests for KokoroTTS using mocked Kokoro pipeline."""

from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.tts import KokoroTTS, TTSError, TTSGenerationError  # noqa: E402


class _FakeResult:
    def __init__(self, audio: np.ndarray) -> None:
        self.audio = audio


class _FakePipeline:
    def __init__(self, chunks: list[np.ndarray]) -> None:
        self._chunks = chunks
        self.calls: list[dict[str, object]] = []

    def __call__(self, text: str, voice: str | None = None, speed: float = 1.0):
        self.calls.append({"text": text, "voice": voice, "speed": speed})
        for chunk in self._chunks:
            yield _FakeResult(chunk)


class TestKokoroTTS(unittest.TestCase):
    def test_defaults_and_invalid_configuration(self) -> None:
        tts = KokoroTTS()
        self.assertEqual(tts.model_id, "hexgrad/Kokoro-82M")
        self.assertEqual(tts.voice, "am_adam")
        self.assertEqual(tts.device, "cpu")
        self.assertEqual(tts.lang_code, "a")
        self.assertEqual(tts.speed, 1.0)
        self.assertIsNone(tts._pipeline)

        with self.assertRaises(TTSError):
            KokoroTTS(voice="  ")
        with self.assertRaises(TTSError):
            KokoroTTS(device="")
        with self.assertRaises(TTSError):
            KokoroTTS(speed=0)
        with self.assertRaises(TTSError):
            KokoroTTS(speed=-0.5)
        with self.assertRaises(TTSError):
            KokoroTTS(speed=float("nan"))

    def test_lazy_init_reuse_chunk_concatenation_and_release(self) -> None:
        chunk1 = np.full(12000, 0.1, dtype=np.float32)  # 0.5s at 24000 Hz
        chunk2 = np.full(24000, -0.1, dtype=np.float32)  # 1.0s at 24000 Hz
        fake_pipeline = _FakePipeline([chunk1, chunk2])
        init_calls: list[dict[str, object]] = []

        def fake_kpipeline(*, lang_code: str, repo_id: str, device: str):
            init_calls.append({"lang_code": lang_code, "repo_id": repo_id, "device": device})
            return fake_pipeline

        fake_kokoro = types.SimpleNamespace(KPipeline=fake_kpipeline)

        with patch.dict(sys.modules, {"kokoro": fake_kokoro}):
            tts = KokoroTTS(voice="am_adam", speed=1.1, device="cpu")
            self.assertIsNone(tts._pipeline)

            with tempfile.TemporaryDirectory() as tmpdir:
                out1 = Path(tmpdir) / "nested" / "first.wav"
                res1 = tts.synthesize("First sentence. Second sentence.", out1)

                self.assertEqual(len(init_calls), 1)
                self.assertEqual(
                    init_calls[0],
                    {"lang_code": "a", "repo_id": "hexgrad/Kokoro-82M", "device": "cpu"},
                )
                self.assertEqual(res1.output_path, out1)
                self.assertEqual(res1.sample_rate, 24000)
                self.assertEqual(res1.duration_seconds, 1.5)
                self.assertEqual(res1.voice, "am_adam")
                self.assertTrue(out1.exists())

                data, sr = sf.read(str(out1), dtype="float32")
                self.assertEqual(sr, 24000)
                self.assertEqual(len(data), 36000)

                # Second call reuses existing pipeline and honors per-call overrides
                out2 = Path(tmpdir) / "second.wav"
                res2 = tts.synthesize("Another line.", out2, voice="af_heart", speed=0.9)
                self.assertEqual(len(init_calls), 1)
                self.assertEqual(res2.voice, "af_heart")
                self.assertEqual(fake_pipeline.calls[1]["voice"], "af_heart")
                self.assertEqual(fake_pipeline.calls[1]["speed"], 0.9)

                # Release clears pipeline; next call re-initializes lazily
                tts.release()
                self.assertIsNone(tts._pipeline)

                out3 = Path(tmpdir) / "third.wav"
                tts.synthesize("After release.", out3)
                self.assertEqual(len(init_calls), 2)

    def test_empty_text_and_invalid_call_params(self) -> None:
        tts = KokoroTTS()
        with self.assertRaises(TTSError):
            tts.synthesize("   ", "outputs/audio/unused.wav")
        with self.assertRaises(TTSError):
            tts.synthesize("Hello", "outputs/audio/unused.wav", speed=0)
        with self.assertRaises(TTSError):
            tts.synthesize("Hello", "outputs/audio/unused.wav", voice="")

    def test_empty_chunks_and_generation_failure(self) -> None:
        empty_pipeline = _FakePipeline([])
        fake_kokoro_empty = types.SimpleNamespace(KPipeline=lambda **_: empty_pipeline)

        with patch.dict(sys.modules, {"kokoro": fake_kokoro_empty}):
            tts = KokoroTTS()
            with tempfile.TemporaryDirectory() as tmpdir:
                with self.assertRaises(TTSGenerationError):
                    tts.synthesize("Hello world.", Path(tmpdir) / "empty.wav")

        def broken_kpipeline(**_kwargs):
            raise RuntimeError("model load boom")

        fake_kokoro_broken = types.SimpleNamespace(KPipeline=broken_kpipeline)
        with patch.dict(sys.modules, {"kokoro": fake_kokoro_broken}):
            tts = KokoroTTS()
            with tempfile.TemporaryDirectory() as tmpdir:
                with self.assertRaises(TTSGenerationError):
                    tts.synthesize("Hello world.", Path(tmpdir) / "broken.wav")


if __name__ == "__main__":
    unittest.main()
