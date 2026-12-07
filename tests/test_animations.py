"""Deterministic unit tests for Ken Burns animation filters and frame calculations."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.video.animations import (  # noqa: E402
    AnimationConfig,
    build_ken_burns_filter,
    calculate_frame_count,
    resolve_animation,
)


class TestAnimations(unittest.TestCase):
    def test_resolve_animation_mapping_and_deterministic_fallback(self) -> None:
        self.assertEqual(resolve_animation("slow_zoom_in"), "zoom_in")
        self.assertEqual(resolve_animation("slow_zoom_out"), "zoom_out")
        self.assertEqual(resolve_animation("zoom_in"), "zoom_in")
        self.assertEqual(resolve_animation("zoom_out"), "zoom_out")
        self.assertEqual(resolve_animation("pan_left"), "pan_left")
        self.assertEqual(resolve_animation("pan_right"), "pan_right")
        self.assertEqual(resolve_animation("static"), "static")

        fallback_seq = [resolve_animation(None, scene_index=i) for i in range(6)]
        self.assertEqual(
            fallback_seq,
            ["zoom_in", "pan_right", "zoom_out", "pan_left", "zoom_in", "static"],
        )

        with self.assertRaises(ValueError):
            resolve_animation("spin_360")

    def test_calculate_frame_count(self) -> None:
        self.assertEqual(calculate_frame_count(5.9, fps=30), 177)
        self.assertEqual(calculate_frame_count(5.825, fps=30), 175)
        self.assertEqual(calculate_frame_count(0.01, fps=30), 1)

        with self.assertRaises(ValueError):
            calculate_frame_count(0.0, fps=30)

    def test_animation_config_bounds(self) -> None:
        with self.assertRaises(ValueError):
            AnimationConfig(max_zoom=1.25)
        with self.assertRaises(ValueError):
            AnimationConfig(pan_zoom=0.9)
        with self.assertRaises(ValueError):
            AnimationConfig(intermediate_scale=0)

    def test_build_ken_burns_filters(self) -> None:
        cfg = AnimationConfig(max_zoom=1.12, pan_zoom=1.10, intermediate_scale=2)

        for anim in ("zoom_in", "zoom_out", "pan_left", "pan_right"):
            vf, uses_zoompan = build_ken_burns_filter(
                anim,
                duration=5.9,
                width=1080,
                height=1920,
                fps=30,
                config=cfg,
            )
            self.assertTrue(uses_zoompan)
            self.assertIn("scale=2160:3840:force_original_aspect_ratio=increase,crop=2160:3840", vf)
            self.assertIn("d=177:s=1080x1920:fps=30", vf)
            self.assertIn("setsar=1", vf)

        vf_static, uses_zoompan_static = build_ken_burns_filter(
            "static",
            duration=5.525,
            width=1080,
            height=1920,
            fps=30,
            config=cfg,
        )
        self.assertFalse(uses_zoompan_static)
        self.assertEqual(
            vf_static,
            "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,format=yuv420p,setsar=1",
        )


if __name__ == "__main__":
    unittest.main()
