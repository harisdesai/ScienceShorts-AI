"""Audio mixing and loudness normalization package for ScienceShorts-AI."""

from src.audio.audio_config import SUPPORTED_MUSIC_EXTENSIONS, AudioMixConfig
from src.audio.mixer import AudioMixer, AudioMixError, AudioMixResult, mix_audio
from src.audio.sound_design import (
    SUPPORTED_SFX_TYPES,
    SoundDesignError,
    generate_ambient_bed,
    render_soundtrack_bed,
    save_sfx_manifest,
    synthesize_sfx,
    validate_sfx_manifest,
)

__all__ = [
    "AudioMixConfig",
    "AudioMixError",
    "AudioMixResult",
    "AudioMixer",
    "SUPPORTED_MUSIC_EXTENSIONS",
    "SUPPORTED_SFX_TYPES",
    "SoundDesignError",
    "generate_ambient_bed",
    "mix_audio",
    "render_soundtrack_bed",
    "save_sfx_manifest",
    "synthesize_sfx",
    "validate_sfx_manifest",
]
