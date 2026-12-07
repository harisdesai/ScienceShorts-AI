"""Faster Whisper transcription package for ScienceShorts-AI."""

from src.subtitles.caption_generator import CaptionError, generate_captions
from src.subtitles.caption_style import CaptionStyle
from src.subtitles.scene_transcription import SceneTranscriptionError, transcribe_scenes
from src.subtitles.transcriber import (
    TranscriptionError,
    TranscriptionResult,
    WhisperTranscriber,
    WordTimestamp,
)

__all__ = [
    "CaptionError",
    "CaptionStyle",
    "SceneTranscriptionError",
    "TranscriptionError",
    "TranscriptionResult",
    "WhisperTranscriber",
    "WordTimestamp",
    "generate_captions",
    "transcribe_scenes",
]
