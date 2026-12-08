"""Configuration for the centralized ScienceShorts-AI video generation pipeline."""

from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from src.audio.audio_config import AudioMixConfig
from src.images.generator import (
    DEFAULT_CFG,
    DEFAULT_CHECKPOINT,
    DEFAULT_HEIGHT,
    DEFAULT_SAMPLER,
    DEFAULT_SCHEDULER,
    DEFAULT_STEPS,
    DEFAULT_WIDTH,
)
from src.subtitles.caption_style import CaptionStyle
from src.tts.engine import DEFAULT_SPEED, DEFAULT_VOICE
from src.video.transitions import (
    DEFAULT_TRANSITION,
    DEFAULT_TRANSITION_DURATION,
    SUPPORTED_TRANSITIONS,
)

DEFAULT_SETTINGS_PATH = Path("outputs") / "config" / "settings.json"
SUPPORTED_PIPELINE_MODES: tuple[str, ...] = ("legacy", "intelligent")
SUPPORTED_VIDEO_ENCODERS: tuple[str, ...] = ("auto", "h264_nvenc", "libx264")
SUPPORTED_SAMPLERS: tuple[str, ...] = ("dpmpp_2m", "euler", "euler_a", "ddim")
SUPPORTED_SCHEDULERS: tuple[str, ...] = ("karras", "normal", "simple")


def _default_audio_mix_config() -> AudioMixConfig:
    return AudioMixConfig(
        music_volume=0.28,
        duck_ratio=2.5,
        fade_in_seconds=0.6,
        fade_out_seconds=2.0,
    )


@dataclass(frozen=True)
class PipelineConfig:
    """Composes existing module configurations for end-to-end pipeline execution."""

    outputs_root: Path = Path("outputs")
    ollama_model: str = "qwen2.5:3b"
    tts_voice: str = DEFAULT_VOICE
    tts_speed: float = DEFAULT_SPEED
    image_checkpoint: str = DEFAULT_CHECKPOINT
    image_width: int = DEFAULT_WIDTH
    image_height: int = DEFAULT_HEIGHT
    image_steps: int = DEFAULT_STEPS
    image_cfg: float = DEFAULT_CFG
    image_sampler: str = DEFAULT_SAMPLER
    image_scheduler: str = DEFAULT_SCHEDULER
    video_width: int = 1080
    video_height: int = 1920
    video_fps: int = 30
    video_encoder: str = "auto"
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
    audio_mix_config: AudioMixConfig = field(default_factory=_default_audio_mix_config)
    allow_transcription_mismatches: bool = False
    job_db_path: Path | None = None
    pipeline_mode: str = "legacy"
    gemini_usage_db_path: Path | None = None
    gemini_model_limits: dict[str, dict[str, int | None]] = field(default_factory=dict)
    gemini_quota_reset_timezone: str = "UTC"

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        caption_dict = asdict(self.caption_style)
        caption_dict["keywords"] = sorted(self.caption_style.keywords)
        return {
            "outputs_root": str(self.outputs_root),
            "ollama_model": self.ollama_model,
            "tts_voice": self.tts_voice,
            "tts_speed": float(self.tts_speed),
            "image_checkpoint": self.image_checkpoint,
            "image_width": int(self.image_width),
            "image_height": int(self.image_height),
            "image_steps": int(self.image_steps),
            "image_cfg": float(self.image_cfg),
            "image_sampler": self.image_sampler,
            "image_scheduler": self.image_scheduler,
            "video_width": int(self.video_width),
            "video_height": int(self.video_height),
            "video_fps": int(self.video_fps),
            "video_encoder": self.video_encoder,
            "use_multishot": bool(self.use_multishot),
            "require_visual_review": bool(self.require_visual_review),
            "enable_animations": bool(self.enable_animations),
            "enable_transitions": bool(self.enable_transitions),
            "transition": self.transition,
            "transition_duration": float(self.transition_duration),
            "enable_subtitles": bool(self.enable_subtitles),
            "caption_style": caption_dict,
            "enable_overlays": bool(self.enable_overlays),
            "overlay_manifest_path": str(self.overlay_manifest_path) if self.overlay_manifest_path else None,
            "enable_music": bool(self.enable_music),
            "music_path": str(self.music_path) if self.music_path else None,
            "enable_sfx": bool(self.enable_sfx),
            "sfx_manifest_path": str(self.sfx_manifest_path) if self.sfx_manifest_path else None,
            "audio_mix_config": asdict(self.audio_mix_config),
            "allow_transcription_mismatches": bool(self.allow_transcription_mismatches),
            "job_db_path": str(self.job_db_path) if self.job_db_path else None,
            "pipeline_mode": self.pipeline_mode,
            "gemini_usage_db_path": str(self.gemini_usage_db_path) if self.gemini_usage_db_path else None,
            "gemini_model_limits": {
                str(model): {
                    "rpm": limits.get("rpm"),
                    "rpd": limits.get("rpd"),
                    "tpm": limits.get("tpm"),
                }
                for model, limits in self.gemini_model_limits.items()
            },
            "gemini_quota_reset_timezone": self.gemini_quota_reset_timezone,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PipelineConfig":
        """Deserialize configuration from a dictionary, filling missing fields with defaults."""
        defaults = cls()
        cap_raw = data.get("caption_style")
        if isinstance(cap_raw, dict):
            cap_kwargs = dict(cap_raw)
            if "keywords" in cap_kwargs and isinstance(cap_kwargs["keywords"], list):
                cap_kwargs["keywords"] = frozenset(str(k) for k in cap_kwargs["keywords"])
            caption_style = CaptionStyle(**cap_kwargs)
        else:
            caption_style = defaults.caption_style

        mix_raw = data.get("audio_mix_config")
        if isinstance(mix_raw, dict):
            audio_mix_config = AudioMixConfig(**mix_raw)
        else:
            audio_mix_config = defaults.audio_mix_config

        return cls(
            outputs_root=Path(str(data.get("outputs_root") or defaults.outputs_root)),
            ollama_model=str(data.get("ollama_model") or defaults.ollama_model),
            tts_voice=str(data.get("tts_voice") or defaults.tts_voice),
            tts_speed=float(data.get("tts_speed", defaults.tts_speed)),
            image_checkpoint=str(data.get("image_checkpoint") or defaults.image_checkpoint),
            image_width=int(data.get("image_width", defaults.image_width)),
            image_height=int(data.get("image_height", defaults.image_height)),
            image_steps=int(data.get("image_steps", defaults.image_steps)),
            image_cfg=float(data.get("image_cfg", defaults.image_cfg)),
            image_sampler=str(data.get("image_sampler") or defaults.image_sampler),
            image_scheduler=str(data.get("image_scheduler") or defaults.image_scheduler),
            video_width=int(data.get("video_width", defaults.video_width)),
            video_height=int(data.get("video_height", defaults.video_height)),
            video_fps=int(data.get("video_fps", defaults.video_fps)),
            video_encoder=str(data.get("video_encoder") or defaults.video_encoder),
            use_multishot=bool(data.get("use_multishot", defaults.use_multishot)),
            require_visual_review=bool(data.get("require_visual_review", defaults.require_visual_review)),
            enable_animations=bool(data.get("enable_animations", defaults.enable_animations)),
            enable_transitions=bool(data.get("enable_transitions", defaults.enable_transitions)),
            transition=str(data.get("transition") or defaults.transition),
            transition_duration=float(data.get("transition_duration", defaults.transition_duration)),
            enable_subtitles=bool(data.get("enable_subtitles", defaults.enable_subtitles)),
            caption_style=caption_style,
            enable_overlays=bool(data.get("enable_overlays", defaults.enable_overlays)),
            overlay_manifest_path=Path(data["overlay_manifest_path"]) if data.get("overlay_manifest_path") else None,
            enable_music=bool(data.get("enable_music", defaults.enable_music)),
            music_path=Path(data["music_path"]) if data.get("music_path") else None,
            enable_sfx=bool(data.get("enable_sfx", defaults.enable_sfx)),
            sfx_manifest_path=Path(data["sfx_manifest_path"]) if data.get("sfx_manifest_path") else None,
            audio_mix_config=audio_mix_config,
            allow_transcription_mismatches=bool(
                data.get("allow_transcription_mismatches", defaults.allow_transcription_mismatches)
            ),
            job_db_path=Path(data["job_db_path"]) if data.get("job_db_path") else None,
            pipeline_mode=str(data.get("pipeline_mode") or defaults.pipeline_mode),
            gemini_usage_db_path=(
                Path(data["gemini_usage_db_path"]) if data.get("gemini_usage_db_path") else None
            ),
            gemini_model_limits={
                str(model): {
                    k: (int(v) if v is not None else None)
                    for k, v in limits.items()
                    if k in ("rpm", "rpd", "tpm")
                }
                for model, limits in (data.get("gemini_model_limits") or {}).items()
                if isinstance(limits, dict)
            },
            gemini_quota_reset_timezone=str(
                data.get("gemini_quota_reset_timezone") or defaults.gemini_quota_reset_timezone
            ),
        )


def validate_pipeline_config(config: PipelineConfig) -> None:
    """Validate PipelineConfig against hardware constraints and supported component options."""
    if not config.ollama_model.strip():
        raise ValueError("ollama_model must be non-empty")
    if not config.tts_voice.strip():
        raise ValueError("tts_voice must be non-empty")
    if not (0.5 <= config.tts_speed <= 2.0):
        raise ValueError(f"tts_speed must be in [0.5, 2.0], got {config.tts_speed}")
    if not config.image_checkpoint.strip():
        raise ValueError("image_checkpoint must be non-empty")
    if not (256 <= config.image_width <= 768) or config.image_width % 8 != 0:
        raise ValueError(
            f"image_width must be a multiple of 8 in [256, 768] for 4GB VRAM, got {config.image_width}"
        )
    if not (256 <= config.image_height <= 1024) or config.image_height % 8 != 0:
        raise ValueError(
            f"image_height must be a multiple of 8 in [256, 1024] for 4GB VRAM, got {config.image_height}"
        )
    if not (1 <= config.image_steps <= 50):
        raise ValueError(f"image_steps must be in [1, 50], got {config.image_steps}")
    if not (1.0 <= config.image_cfg <= 20.0):
        raise ValueError(f"image_cfg must be in [1.0, 20.0], got {config.image_cfg}")
    if config.image_sampler not in SUPPORTED_SAMPLERS:
        raise ValueError(f"Unsupported image_sampler: {config.image_sampler!r}")
    if config.image_scheduler not in SUPPORTED_SCHEDULERS:
        raise ValueError(f"Unsupported image_scheduler: {config.image_scheduler!r}")
    if config.video_width < 360 or config.video_height < 360 or config.video_width % 2 != 0 or config.video_height % 2 != 0:
        raise ValueError("video_width and video_height must be even integers >= 360")
    if config.video_fps not in (24, 30, 60):
        raise ValueError(f"video_fps must be 24, 30, or 60, got {config.video_fps}")
    if config.video_encoder not in SUPPORTED_VIDEO_ENCODERS:
        raise ValueError(f"Unsupported video_encoder: {config.video_encoder!r}")
    if config.transition not in SUPPORTED_TRANSITIONS:
        raise ValueError(f"Unsupported transition: {config.transition!r}")
    if not (0.0 <= config.transition_duration <= 2.0):
        raise ValueError(f"transition_duration must be in [0.0, 2.0], got {config.transition_duration}")
    if not (24 <= config.caption_style.font_size <= 140):
        raise ValueError(f"caption_style.font_size must be in [24, 140], got {config.caption_style.font_size}")
    if config.pipeline_mode not in SUPPORTED_PIPELINE_MODES:
        raise ValueError(
            f"Unsupported pipeline_mode: {config.pipeline_mode!r} "
            f"(expected one of {SUPPORTED_PIPELINE_MODES})"
        )
    if not str(config.gemini_quota_reset_timezone or "").strip():
        raise ValueError("gemini_quota_reset_timezone must be non-empty")
    try:
        ZoneInfo(config.gemini_quota_reset_timezone)
    except (ZoneInfoNotFoundError, KeyError, ValueError) as exc:
        raise ValueError(
            f"Invalid gemini_quota_reset_timezone: {config.gemini_quota_reset_timezone!r}"
        ) from exc
    if not isinstance(config.gemini_model_limits, dict):
        raise ValueError("gemini_model_limits must be a dictionary")
    for model_name, limits in config.gemini_model_limits.items():
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("gemini_model_limits keys must be non-empty model names")
        if not isinstance(limits, dict):
            raise ValueError(f"gemini_model_limits[{model_name!r}] must be a dictionary")
        for key, val in limits.items():
            if key not in ("rpm", "rpd", "tpm"):
                raise ValueError(f"Unsupported quota limit key {key!r} for model {model_name!r}")
            if val is not None and (isinstance(val, bool) or not isinstance(val, int) or val < 1):
                raise ValueError(
                    f"Quota limit {key!r} for model {model_name!r} must be None or a positive integer"
                )


def save_settings(
    config: PipelineConfig,
    settings_path: Path | str = DEFAULT_SETTINGS_PATH,
) -> Path:
    """Validate and atomically persist PipelineConfig to JSON."""
    validate_pipeline_config(config)
    target = Path(settings_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".staging_cfg_") as tmp:
        staged = Path(tmp) / target.name
        staged.write_text(
            json.dumps(config.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        shutil.move(str(staged), str(target))
    return target


def load_settings(settings_path: Path | str = DEFAULT_SETTINGS_PATH) -> PipelineConfig:
    """Load PipelineConfig from JSON, returning defaults if the file does not exist."""
    target = Path(settings_path)
    if not target.exists():
        return PipelineConfig()
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Settings file must contain a JSON object: {target}")
    cfg = PipelineConfig.from_dict(data)
    validate_pipeline_config(cfg)
    return cfg


def reset_settings(settings_path: Path | str = DEFAULT_SETTINGS_PATH) -> PipelineConfig:
    """Reset local settings file to default PipelineConfig values."""
    defaults = PipelineConfig()
    save_settings(defaults, settings_path)
    return defaults


    def __post_init__(self) -> None:
        if self.enable_music and self.music_path is None and self.sfx_manifest_path is None:
            raise ValueError(
                "music_path or sfx_manifest_path must be provided when enable_music=True"
            )
