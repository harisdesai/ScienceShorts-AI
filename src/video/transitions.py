"""Configurable visual-only scene transitions for FFmpeg video composition."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SUPPORTED_TRANSITIONS: tuple[str, ...] = (
    "cut",
    "crossfade",
    "fade_black",
    "fade_white",
)

XFADE_TRANSITION_MAP: dict[str, str] = {
    "crossfade": "fade",
    "fade_black": "fadeblack",
    "fade_white": "fadewhite",
}

DEFAULT_TRANSITION = "crossfade"
DEFAULT_TRANSITION_DURATION = 0.25


@dataclass(frozen=True)
class TransitionConfig:
    """Configuration for visual-only transitions between scenes."""

    transition: str = DEFAULT_TRANSITION
    duration: float = DEFAULT_TRANSITION_DURATION

    def __post_init__(self) -> None:
        if self.transition not in SUPPORTED_TRANSITIONS:
            raise ValueError(
                f"Unsupported transition {self.transition!r}; "
                f"expected one of {SUPPORTED_TRANSITIONS}"
            )
        if self.duration < 0 or self.duration > 1.0:
            raise ValueError(
                f"Transition duration must be between 0.0 and 1.0s, got {self.duration}"
            )
        if self.transition != "cut" and self.duration <= 0:
            raise ValueError(
                f"Transition {self.transition!r} requires a positive duration"
            )


def validate_transition_durations(
    audio_durations: list[float],
    config: TransitionConfig,
) -> None:
    """Ensure every scene is long enough to support the configured transition overlap."""
    if not audio_durations:
        raise ValueError("audio_durations must not be empty")
    if any(d <= 0 for d in audio_durations):
        raise ValueError("All audio durations must be positive")
    if config.transition == "cut" or len(audio_durations) < 2:
        return
    min_dur = min(audio_durations)
    if config.duration >= min_dur / 2.0:
        raise ValueError(
            f"Transition duration ({config.duration}s) must be less than half of the "
            f"shortest scene duration ({min_dur}s)"
        )


def compute_compensated_visual_durations(
    audio_durations: list[float],
    config: TransitionConfig,
) -> list[float]:
    """Extend non-final scene visual durations by transition overlap to preserve total time."""
    validate_transition_durations(audio_durations, config)
    if config.transition == "cut" or len(audio_durations) < 2:
        return [round(d, 3) for d in audio_durations]

    compensated = [round(d + config.duration, 3) for d in audio_durations[:-1]]
    compensated.append(round(audio_durations[-1], 3))
    return compensated


def compute_xfade_offsets(
    audio_durations: list[float],
    config: TransitionConfig,
) -> list[float]:
    """Compute cumulative xfade offsets aligned with each scene's narration start."""
    validate_transition_durations(audio_durations, config)
    if config.transition == "cut" or len(audio_durations) < 2:
        return []

    offsets: list[float] = []
    running = 0.0
    for d in audio_durations[:-1]:
        running = round(running + d, 3)
        offsets.append(running)
    return offsets


def escape_ffmpeg_filter_path(path: Path | str) -> str:
    """Escape a filesystem path (including Windows drive colons) for FFmpeg filter arguments."""
    posix = Path(path).resolve().as_posix()
    return (
        posix.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace("[", "\\[")
        .replace("]", "\\]")
    )


def build_xfade_filter_complex(
    audio_durations: list[float],
    config: TransitionConfig,
    *,
    subtitles_path: Path | str | None = None,
) -> str:
    """Build FFmpeg filter_complex combining visual xfade transitions, optional ASS, and audio concat."""
    n = len(audio_durations)
    offsets = compute_xfade_offsets(audio_durations, config)
    xfade_name = XFADE_TRANSITION_MAP[config.transition]

    filters: list[str] = []
    # Normalize timebase across segments so xfade timestamps align cleanly.
    for i in range(n):
        filters.append(f"[{i}:v]settb=AVTB,fps=30[v{i}]")

    prev_label = "v0"
    for idx, offset in enumerate(offsets):
        next_input = f"v{idx + 1}"
        out_label = "vout_raw" if idx == len(offsets) - 1 else f"vx{idx + 1}"
        filters.append(
            f"[{prev_label}][{next_input}]xfade=transition={xfade_name}:"
            f"duration={config.duration:.3f}:offset={offset:.3f}[{out_label}]"
        )
        prev_label = out_label

    if subtitles_path is not None:
        escaped_ass = escape_ffmpeg_filter_path(subtitles_path)
        filters.append(f"[{prev_label}]ass='{escaped_ass}',format=yuv420p[vout]")
    else:
        filters.append(f"[{prev_label}]format=yuv420p[vout]")

    audio_inputs = "".join(f"[{n + i}:a]" for i in range(n))
    filters.append(f"{audio_inputs}concat=n={n}:v=0:a=1[aout]")
    return ";".join(filters)
