"""Configurable audio mixing, ducking, and loudness normalization settings."""

from __future__ import annotations

from dataclasses import dataclass

SUPPORTED_MUSIC_EXTENSIONS: tuple[str, ...] = (".wav", ".mp3")


@dataclass(frozen=True)
class AudioMixConfig:
    """Configuration for background music mixing, sidechain ducking, and EBU R128 loudnorm."""

    music_volume: float = 0.12
    duck_threshold: float = 0.02
    duck_ratio: float = 4.0
    duck_attack_ms: float = 20.0
    duck_release_ms: float = 250.0
    fade_in_seconds: float = 1.0
    fade_out_seconds: float = 1.5
    target_lufs: float = -14.0
    target_tp: float = -1.0
    target_lra: float = 11.0
    audio_sample_rate: int = 44100
    audio_bitrate: str = "192k"

    def __post_init__(self) -> None:
        if not (0.0 <= self.music_volume <= 1.0):
            raise ValueError(f"music_volume must be in [0.0, 1.0], got {self.music_volume}")
        if not (0.0 < self.duck_threshold <= 1.0):
            raise ValueError(f"duck_threshold must be in (0.0, 1.0], got {self.duck_threshold}")
        if not (1.0 <= self.duck_ratio <= 20.0):
            raise ValueError(f"duck_ratio must be in [1.0, 20.0], got {self.duck_ratio}")
        if self.duck_attack_ms <= 0 or self.duck_release_ms <= 0:
            raise ValueError("duck_attack_ms and duck_release_ms must be positive")
        if self.fade_in_seconds < 0 or self.fade_out_seconds < 0:
            raise ValueError("fade_in_seconds and fade_out_seconds must be non-negative")
        if not (-70.0 <= self.target_lufs <= -5.0):
            raise ValueError(f"target_lufs must be in [-70.0, -5.0], got {self.target_lufs}")
        if not (-9.0 <= self.target_tp <= 0.0):
            raise ValueError(f"target_tp must be in [-9.0, 0.0], got {self.target_tp}")
        if self.audio_sample_rate <= 0:
            raise ValueError("audio_sample_rate must be positive")
