"""Configuration for the centralized ScienceShorts-AI video generation pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from src.audio.audio_config import AudioMixConfig
from src.subtitles.caption_style import CaptionStyle
from src.tts.engine import DEFAULT_SPEED, DEFAULT_VOICE
from src.video.transitions import DEFAULT_TRANSITION, DEFAULT_TRANSITION_DURATION


@dataclass(frozen=True)
class PipelineConfig:
    """Composes existing module configurations for end-to-end pipeline execution."""

    outputs_root: Path = Path("outputs")
    ollama_model: str = "qwen2.5:3b"
    tts_voice: str = DEFAULT_VOICE
    tts_speed: float = DEFAULT_SPEED
    use_multishot: bool = True
    require_visual_review: bool = True
    enable_animations: bool = True
    enable_transitions: bool = True
    transition: str = DEFAULT_TRANSITION
    transition_duration: float = DEFAULT_TRANSITION_DURATION
    enable_subtitles: bool = True
    caption_style: CaptionStyle = field(default_factory=CaptionStyle.kinetic)
    enable_overlays: bool = True
    overlay_manifest_path: Path | None = None
    enable_music: bool = False
    music_path: Path | None = None
    enable_sfx: bool = True
    sfx_manifest_path: Path | None = None
    audio_mix_config: AudioMixConfig = field(
        default_factory=lambda: AudioMixConfig(
            music_volume=0.28,
            duck_ratio=2.5,
            fade_in_seconds=0.6,
            fade_out_seconds=2.0,
        )
    )
    allow_transcription_mismatches: bool = False
    job_db_path: Path | None = None

    def __post_init__(self) -> None:
        if self.enable_music and self.music_path is None and self.sfx_manifest_path is None:
            raise ValueError(
                "music_path or sfx_manifest_path must be provided when enable_music=True"
            )
