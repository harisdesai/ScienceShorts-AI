"""Configurable Ken Burns animation filters for FFmpeg video composition."""

from __future__ import annotations

from dataclasses import dataclass

CANONICAL_ANIMATIONS: tuple[str, ...] = (
    "zoom_in",
    "zoom_out",
    "pan_left",
    "pan_right",
    "static",
)

ANIMATION_ALIASES: dict[str, str] = {
    "zoom_in": "zoom_in",
    "slow_zoom_in": "zoom_in",
    "zoom_out": "zoom_out",
    "slow_zoom_out": "zoom_out",
    "pan_left": "pan_left",
    "pan_right": "pan_right",
    "static": "static",
}

DEFAULT_ANIMATION_SEQUENCE: tuple[str, ...] = (
    "zoom_in",
    "pan_right",
    "zoom_out",
    "pan_left",
    "zoom_in",
    "static",
)


@dataclass(frozen=True)
class AnimationConfig:
    """Parameters controlling Ken Burns motion subtlety and intermediate scaling."""

    max_zoom: float = 1.12
    pan_zoom: float = 1.10
    intermediate_scale: int = 2

    def __post_init__(self) -> None:
        if not (1.0 <= self.max_zoom <= 1.15):
            raise ValueError(f"max_zoom must be between 1.0 and 1.15, got {self.max_zoom}")
        if not (1.0 <= self.pan_zoom <= 1.15):
            raise ValueError(f"pan_zoom must be between 1.0 and 1.15, got {self.pan_zoom}")
        if self.intermediate_scale < 1:
            raise ValueError(
                f"intermediate_scale must be >= 1, got {self.intermediate_scale}"
            )


def resolve_animation(animation: str | None, *, scene_index: int = 0) -> str:
    """Map script animation names to canonical effects, or select deterministically."""
    if animation is None or not str(animation).strip():
        return DEFAULT_ANIMATION_SEQUENCE[scene_index % len(DEFAULT_ANIMATION_SEQUENCE)]

    key = str(animation).strip().lower()
    if key not in ANIMATION_ALIASES:
        raise ValueError(
            f"Unsupported animation {animation!r}; expected one of {sorted(ANIMATION_ALIASES)}"
        )
    return ANIMATION_ALIASES[key]


def calculate_frame_count(duration: float, fps: int = 30) -> int:
    """Calculate total output frames from actual narration duration and target FPS."""
    if duration <= 0:
        raise ValueError(f"duration must be positive, got {duration}")
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    return max(1, round(duration * fps))


def build_ken_burns_filter(
    animation: str,
    *,
    duration: float,
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
    config: AnimationConfig | None = None,
    fit_mode: str = "crop",
) -> tuple[str, bool]:
    """Build an FFmpeg -vf filter string and return (filter_str, uses_zoompan)."""
    cfg = config or AnimationConfig()
    effect = resolve_animation(animation)
    total_frames = calculate_frame_count(duration, fps=fps)

    if fit_mode == "contain_pad":
        base_scale_fmt = (
            "scale={w}:{h}:force_original_aspect_ratio=decrease,"
            "pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:black,format=yuv420p,setsar=1"
        )
    else:
        base_scale_fmt = (
            "scale={w}:{h}:force_original_aspect_ratio=increase,"
            "crop={w}:{h},format=yuv420p,setsar=1"
        )

    if effect == "static":
        return base_scale_fmt.format(w=width, h=height), False

    inter_w = width * cfg.intermediate_scale
    inter_h = height * cfg.intermediate_scale
    denom = max(1, total_frames - 1)
    effective_max_zoom = min(cfg.max_zoom, 1.06) if fit_mode == "contain_pad" else cfg.max_zoom
    effective_pan_zoom = min(cfg.pan_zoom, 1.05) if fit_mode == "contain_pad" else cfg.pan_zoom
    zoom_delta = round(effective_max_zoom - 1.0, 4)

    if effect == "zoom_in":
        z_expr = f"1+{zoom_delta}*(on/{denom})"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih/2-(ih/zoom/2)"
    elif effect == "zoom_out":
        z_expr = f"{effective_max_zoom}-{zoom_delta}*(on/{denom})"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih/2-(ih/zoom/2)"
    elif effect == "pan_left":
        z_expr = f"{effective_pan_zoom}"
        x_expr = f"(iw-iw/zoom)*(1-on/{denom})"
        y_expr = "ih/2-(ih/zoom/2)"
    else:  # pan_right
        z_expr = f"{effective_pan_zoom}"
        x_expr = f"(iw-iw/zoom)*(on/{denom})"
        y_expr = "ih/2-(ih/zoom/2)"

    inter_scale = base_scale_fmt.format(w=inter_w, h=inter_h)
    vf = (
        f"{inter_scale},"
        f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':"
        f"d={total_frames}:s={width}x{height}:fps={fps},"
        f"format=yuv420p,setsar=1"
    )
    return vf, True
