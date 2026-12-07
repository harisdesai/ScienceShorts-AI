"""Reusable local Faster Whisper transcriber with word-level timestamps."""

from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_WHISPER_MODEL = "base.en"
DEFAULT_DEVICE = "cpu"
DEFAULT_COMPUTE_TYPE = "int8"
DEFAULT_LANGUAGE = "en"


class TranscriptionError(Exception):
    """Raised when Whisper model loading, input validation, or transcription fails."""


@dataclass(frozen=True)
class WordTimestamp:
    """Single transcribed word with scene-relative timestamps and confidence."""

    word: str
    start: float
    end: float
    confidence: float


@dataclass(frozen=True)
class TranscriptionResult:
    """Result of transcribing one audio file."""

    text: str
    words: tuple[WordTimestamp, ...]
    language: str


class WhisperTranscriber:
    """Lazy-initialized local Faster Whisper transcription engine."""

    def __init__(
        self,
        model_size: str = DEFAULT_WHISPER_MODEL,
        device: str = DEFAULT_DEVICE,
        compute_type: str = DEFAULT_COMPUTE_TYPE,
        language: str = DEFAULT_LANGUAGE,
        word_timestamps: bool = True,
    ) -> None:
        if not isinstance(model_size, str) or not model_size.strip():
            raise TranscriptionError("'model_size' must be a non-empty string")
        if not isinstance(device, str) or not device.strip():
            raise TranscriptionError("'device' must be a non-empty string")
        if not isinstance(compute_type, str) or not compute_type.strip():
            raise TranscriptionError("'compute_type' must be a non-empty string")
        if not isinstance(language, str) or not language.strip():
            raise TranscriptionError("'language' must be a non-empty string")

        self.model_size = model_size.strip()
        self.device = device.strip()
        self.compute_type = compute_type.strip()
        self.language = language.strip()
        self.word_timestamps = bool(word_timestamps)
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            try:
                from faster_whisper import WhisperModel

                self._model = WhisperModel(
                    self.model_size,
                    device=self.device,
                    compute_type=self.compute_type,
                )
            except Exception as exc:
                raise TranscriptionError(
                    f"Failed to load WhisperModel ({self.model_size} on {self.device}): {exc}"
                ) from exc
        return self._model

    def transcribe(self, audio_path: Path | str) -> TranscriptionResult:
        """Transcribe an audio file and extract word-level timestamps and confidences."""
        path = Path(audio_path)
        if not path.exists() or not path.is_file():
            raise TranscriptionError(f"Audio file not found: {path}")

        model = self._get_model()

        try:
            segments, info = model.transcribe(
                str(path),
                language=self.language,
                word_timestamps=self.word_timestamps,
            )
            segment_list = list(segments)
        except Exception as exc:
            raise TranscriptionError(f"Transcription failed for {path}: {exc}") from exc

        words: list[WordTimestamp] = []
        text_parts: list[str] = []

        for seg in segment_list:
            seg_text = str(getattr(seg, "text", "")).strip()
            if seg_text:
                text_parts.append(seg_text)

            seg_words = getattr(seg, "words", None) or []
            for item in seg_words:
                raw_word = str(getattr(item, "word", "")).strip()
                if not raw_word:
                    continue
                start = round(float(getattr(item, "start", -1.0)), 3)
                end = round(float(getattr(item, "end", -1.0)), 3)
                prob = float(getattr(item, "probability", 0.0))
                if start < 0.0 or end < start:
                    raise TranscriptionError(
                        f"Invalid word timestamp for {raw_word!r} in {path}: "
                        f"start={start}, end={end}"
                    )
                words.append(
                    WordTimestamp(
                        word=raw_word,
                        start=start,
                        end=end,
                        confidence=round(prob, 4),
                    )
                )

        if not words:
            raise TranscriptionError(f"Whisper produced no word timestamps for {path}")

        detected_lang = str(getattr(info, "language", self.language) or self.language)
        return TranscriptionResult(
            text=" ".join(text_parts).strip(),
            words=tuple(words),
            language=detected_lang,
        )

    def release(self) -> None:
        """Release the loaded WhisperModel and free memory."""
        self._model = None
        gc.collect()
