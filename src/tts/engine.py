"""Reusable local text-to-speech engine backed by Kokoro-82M and soundfile."""

from __future__ import annotations

import gc
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_MODEL_ID = "hexgrad/Kokoro-82M"
DEFAULT_VOICE = "am_adam"
DEFAULT_DEVICE = "cpu"
DEFAULT_LANG_CODE = "a"
DEFAULT_SPEED = 1.0
SAMPLE_RATE = 24000


class TTSError(Exception):
    """Base exception for TTS configuration and synthesis errors."""


class TTSGenerationError(TTSError):
    """Raised when Kokoro model initialization, inference, or audio writing fails."""


@dataclass(frozen=True)
class TTSResult:
    """Metadata returned after synthesizing audio to a WAV file."""

    output_path: Path
    duration_seconds: float
    sample_rate: int
    voice: str


def _to_numpy_1d(chunk: Any) -> Any:
    """Extract a 1D float32 numpy array from a Kokoro pipeline chunk."""
    import numpy as np

    audio = getattr(chunk, "audio", None)
    if audio is None and isinstance(chunk, (tuple, list)) and len(chunk) >= 3:
        audio = chunk[2]
    if audio is None:
        audio = chunk

    if hasattr(audio, "detach"):
        audio = audio.detach().cpu().numpy()

    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    return arr


class KokoroTTS:
    """Lazy-initialized local Kokoro TTS engine."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        voice: str = DEFAULT_VOICE,
        device: str = DEFAULT_DEVICE,
        lang_code: str = DEFAULT_LANG_CODE,
        speed: float = DEFAULT_SPEED,
    ) -> None:
        self._validate_non_empty(model_id, "model_id")
        self._validate_non_empty(voice, "voice")
        self._validate_non_empty(device, "device")
        self._validate_non_empty(lang_code, "lang_code")
        self._validate_speed(speed)

        self.model_id = model_id.strip()
        self.voice = voice.strip()
        self.device = device.strip()
        self.lang_code = lang_code.strip()
        self.speed = float(speed)
        self._pipeline: Any = None

    @staticmethod
    def _validate_non_empty(value: str, name: str) -> None:
        if not isinstance(value, str) or not value.strip():
            raise TTSError(f"'{name}' must be a non-empty string")

    @staticmethod
    def _validate_speed(speed: float) -> None:
        if (
            isinstance(speed, bool)
            or not isinstance(speed, (int, float))
            or not math.isfinite(speed)
            or speed <= 0
        ):
            raise TTSError(f"'speed' must be a positive finite number, got {speed!r}")

    def _get_pipeline(self) -> Any:
        if self._pipeline is None:
            try:
                from kokoro import KPipeline

                self._pipeline = KPipeline(
                    lang_code=self.lang_code,
                    repo_id=self.model_id,
                    device=self.device,
                )
            except Exception as exc:
                raise TTSGenerationError(
                    f"Failed to initialize Kokoro pipeline ({self.model_id} on {self.device}): {exc}"
                ) from exc
        return self._pipeline

    def synthesize(
        self,
        text: str,
        output_path: Path | str,
        *,
        voice: str | None = None,
        speed: float | None = None,
    ) -> TTSResult:
        """Synthesize text to a 24 kHz WAV file and return audio metadata."""
        if not isinstance(text, str) or not text.strip():
            raise TTSError("'text' must be a non-empty string")

        effective_voice = self.voice if voice is None else voice
        self._validate_non_empty(effective_voice, "voice")
        effective_voice = effective_voice.strip()

        effective_speed = self.speed if speed is None else float(speed)
        self._validate_speed(effective_speed)

        out_path = Path(output_path)
        if not str(out_path).strip():
            raise TTSError("'output_path' must be a non-empty path")

        pipeline = self._get_pipeline()

        try:
            import numpy as np
            import soundfile as sf

            chunks: list[Any] = []
            for chunk in pipeline(text.strip(), voice=effective_voice, speed=effective_speed):
                arr = _to_numpy_1d(chunk)
                if arr.size > 0:
                    chunks.append(arr)

            if not chunks:
                raise TTSGenerationError("Kokoro produced no audio chunks for the given text")

            audio = np.concatenate(chunks, axis=0)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_path), audio, SAMPLE_RATE)
        except TTSError:
            raise
        except Exception as exc:
            raise TTSGenerationError(f"TTS generation failed: {exc}") from exc

        duration_seconds = round(float(audio.shape[0]) / SAMPLE_RATE, 3)
        return TTSResult(
            output_path=out_path,
            duration_seconds=duration_seconds,
            sample_rate=SAMPLE_RATE,
            voice=effective_voice,
        )

    def release(self) -> None:
        """Release the loaded Kokoro pipeline and free memory."""
        self._pipeline = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
