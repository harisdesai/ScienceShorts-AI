"""Deterministic unit tests for FFmpeg scene transitions and timing compensation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.video.transitions import (  # noqa: E402
    DEFAULT_TRANSITION,
    DEFAULT_TRANSITION_DURATION,
    TransitionConfig,
    build_xfade_filter_complex,
    compute_compensated_visual_durations,
    compute_xfade_offsets,
)


class TestTransitions(unittest.TestCase):
    def test_defaults_and_config_validation(self) -> None:
        cfg = TransitionConfig()
        self.assertEqual(cfg.transition, DEFAULT_TRANSITION)
        self.assertEqual(cfg.transition, "crossfade")
        self.assertEqual(cfg.duration, DEFAULT_TRANSITION_DURATION)
        self.assertEqual(cfg.duration, 0.25)

        with self.assertRaises(ValueError):
            TransitionConfig(transition="wipe_diagonal")
        with self.assertRaises(ValueError):
            TransitionConfig(transition="crossfade", duration=0.0)
        with self.assertRaises(ValueError):
            TransitionConfig(transition="crossfade", duration=1.5)
        with self.assertRaises(ValueError):
            TransitionConfig(transition="crossfade", duration=-0.1)

    def test_compensated_durations_and_offsets_preserve_total_duration(self) -> None:
        audio_durations = [5.9, 5.825, 6.025, 5.475, 6.1, 5.525]
        cfg = TransitionConfig(transition="crossfade", duration=0.25)

        visual_durations = compute_compensated_visual_durations(audio_durations, cfg)
        self.assertEqual(visual_durations, [6.15, 6.075, 6.275, 5.725, 6.35, 5.525])

        offsets = compute_xfade_offsets(audio_durations, cfg)
        self.assertEqual(offsets, [5.9, 11.725, 17.75, 23.225, 29.325])

        # Last offset + last scene visual duration == exact sum of audio durations
        total_video = round(offsets[-1] + visual_durations[-1], 3)
        total_audio = round(sum(audio_durations), 3)
        self.assertEqual(total_video, total_audio)
        self.assertEqual(total_video, 34.85)

    def test_cut_transition_makes_no_overlap(self) -> None:
        audio_durations = [5.0, 6.0, 7.0]
        cfg = TransitionConfig(transition="cut", duration=0.0)
        self.assertEqual(compute_compensated_visual_durations(audio_durations, cfg), [5.0, 6.0, 7.0])
        self.assertEqual(compute_xfade_offsets(audio_durations, cfg), [])

    def test_rejects_transition_too_long_for_scene(self) -> None:
        with self.assertRaises(ValueError):
            compute_compensated_visual_durations(
                [0.4, 5.0],
                TransitionConfig(transition="crossfade", duration=0.25),
            )

    def test_build_xfade_filter_complex_variants(self) -> None:
        durations = [5.0, 6.0, 7.0]
        for name, xfade_name in (
            ("crossfade", "fade"),
            ("fade_black", "fadeblack"),
            ("fade_white", "fadewhite"),
        ):
            fc = build_xfade_filter_complex(
                durations,
                TransitionConfig(transition=name, duration=0.25),
            )
            self.assertIn(f"xfade=transition={xfade_name}:duration=0.250:offset=5.000", fc)
            self.assertIn(f"xfade=transition={xfade_name}:duration=0.250:offset=11.000", fc)
            self.assertIn("concat=n=3:v=0:a=1[aout]", fc)
            self.assertIn("format=yuv420p[vout]", fc)


if __name__ == "__main__":
    unittest.main()
