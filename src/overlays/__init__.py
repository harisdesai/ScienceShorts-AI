"""Modular scientific overlay package using ASS vector graphics and typography."""

from src.overlays.generator import (
    CAPTION_ZONE_Y_MAX,
    CAPTION_ZONE_Y_MIN,
    OVERLAY_TYPES,
    OverlayError,
    generate_overlays_ass,
    save_overlay_manifest,
    validate_overlay_manifest,
)

__all__ = [
    "CAPTION_ZONE_Y_MAX",
    "CAPTION_ZONE_Y_MIN",
    "OVERLAY_TYPES",
    "OverlayError",
    "generate_overlays_ass",
    "save_overlay_manifest",
    "validate_overlay_manifest",
]
