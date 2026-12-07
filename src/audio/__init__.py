"""Audio mixing and loudness normalization package for ScienceShorts-AI."""

from src.audio.audio_config import SUPPORTED_MUSIC_EXTENSIONS, AudioMixConfig
from src.audio.mixer import AudioMixer, AudioMixError, AudioMixResult, mix_audio

__all__ = [
    "AudioMixConfig",
    "AudioMixError",
    "AudioMixResult",
    "AudioMixer",
    "SUPPORTED_MUSIC_EXTENSIONS",
    "mix_audio",
]
