"""Text-to-speech package for ScienceShorts-AI."""

from src.tts.engine import KokoroTTS, TTSError, TTSGenerationError, TTSResult

__all__ = ["KokoroTTS", "TTSError", "TTSGenerationError", "TTSResult"]
