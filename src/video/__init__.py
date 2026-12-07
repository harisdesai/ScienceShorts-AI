"""FFmpeg-based video composition package for ScienceShorts-AI."""

from src.video.animations import (
    AnimationConfig,
    build_ken_burns_filter,
    calculate_frame_count,
    resolve_animation,
)
from src.video.composer import VideoComposer, VideoCompositionError, VideoResult, compose_video
from src.video.transitions import (
    DEFAULT_TRANSITION,
    DEFAULT_TRANSITION_DURATION,
    SUPPORTED_TRANSITIONS,
    TransitionConfig,
    build_xfade_filter_complex,
    compute_compensated_visual_durations,
    compute_xfade_offsets,
    escape_ffmpeg_filter_path,
)
from src.video.ffmpeg_client import (
    FFmpegClient,
    FFmpegError,
    FFmpegExecutionError,
    FFmpegNotFoundError,
    FFmpegTimeoutError,
)

__all__ = [
    "AnimationConfig",
    "DEFAULT_TRANSITION",
    "DEFAULT_TRANSITION_DURATION",
    "FFmpegClient",
    "FFmpegError",
    "FFmpegExecutionError",
    "FFmpegNotFoundError",
    "FFmpegTimeoutError",
    "SUPPORTED_TRANSITIONS",
    "TransitionConfig",
    "VideoComposer",
    "VideoCompositionError",
    "VideoResult",
    "build_ken_burns_filter",
    "build_xfade_filter_complex",
    "calculate_frame_count",
    "compose_video",
    "compute_compensated_visual_durations",
    "compute_xfade_offsets",
    "escape_ffmpeg_filter_path",
    "resolve_animation",
]
