"""Deterministic unit tests for scientific ASS overlays and safe-zone validation."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.overlays import (  # noqa: E402
    OverlayError,
    generate_overlays_ass,
    save_overlay_manifest,
    validate_overlay_manifest,
)
from src.video.transitions import (  # noqa: E402
    TransitionConfig,
    build_multishot_xfade_filter_complex,
)


def _sample_manifest() -> dict:
    return {
        "script_id": "earth_test",
        "overlays": [
            {
                "overlay_id": "opening_title",
                "overlay_type": "text_label",
                "start_time": 0.2,
                "end_time": 4.8,
                "text": "WHAT IF EARTH STOPPED SPINNING?",
                "x": 540,
                "y": 260,
                "badge": True,
            },
            {
                "overlay_id": "speed_callout",
                "overlay_type": "numeric_callout",
                "start_time": 5.3,
                "end_time": 11.3,
                "text": "1,670 KM/H",
                "sublabel": "EQUATORIAL ROTATION SPEED",
                "x": 540,
                "y": 280,
            },
            {
                "overlay_id": "momentum_arrow",
                "overlay_type": "motion_arrow",
                "direction": "right",
                "start_time": 12.0,
                "end_time": 17.0,
                "text": "ILLUSTRATIVE MOMENTUM",
                "x": 540,
                "y": 300,
                "is_illustrative": True,
            },
            {
                "overlay_id": "rot_ind",
                "overlay_type": "rotation_indicator",
                "direction": "ccw",
                "start_time": 18.0,
                "end_time": 21.0,
                "text": "EARTH ROTATION",
                "x": 540,
                "y": 300,
            },
        ],
    }


class TestOverlays(unittest.TestCase):
    def test_generate_overlays_ass_all_types_and_animations(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            manifest_path = save_overlay_manifest(_sample_manifest(), root / "overlay_manifest.json")
            res = generate_overlays_ass(manifest_path)

            self.assertEqual(res["overlay_count"], 4)
            self.assertGreaterEqual(res["event_count"], 5)

            ass_text = Path(res["output_path"]).read_text(encoding="utf-8")
            self.assertIn("PlayResX: 1080", ass_text)
            self.assertIn("PlayResY: 1920", ass_text)
            self.assertIn("WHAT IF EARTH STOPPED SPINNING?", ass_text)
            self.assertIn("1,670 KM/H", ass_text)
            self.assertIn(r"\fad(250,250)", ass_text)
            self.assertIn(r"\t(0,220,\fscx100\fscy100)", ass_text)
            self.assertIn(r"\p1}", ass_text)
            self.assertIn(r"{\p0}", ass_text)

    def test_safe_zone_and_caption_collision_rejection(self) -> None:
        bad_caption_collision = {
            "script_id": "earth_test",
            "overlays": [
                {
                    "overlay_id": "colliding",
                    "overlay_type": "text_label",
                    "start_time": 0.0,
                    "end_time": 2.0,
                    "text": "COLLIDES",
                    "x": 540,
                    "y": 1400,  # Inside bottom-center caption band [1220, 1620]
                }
            ],
        }
        with self.assertRaises(OverlayError) as ctx:
            validate_overlay_manifest(bad_caption_collision, avoid_caption_collision=True)
        self.assertIn("collides with bottom-center caption zone", str(ctx.exception))

        bad_top_ui = {
            "script_id": "earth_test",
            "overlays": [
                {
                    "overlay_id": "top_ui",
                    "overlay_type": "text_label",
                    "start_time": 0.0,
                    "end_time": 2.0,
                    "text": "TOO HIGH",
                    "x": 540,
                    "y": 50,
                }
            ],
        }
        with self.assertRaises(OverlayError):
            validate_overlay_manifest(bad_top_ui)

    def test_multishot_filter_chains_overlays_and_captions(self) -> None:
        fc = build_multishot_xfade_filter_complex(
            [1, 2],
            [5.0, 5.0],
            TransitionConfig("crossfade", 0.25),
            subtitles_path=Path(r"C:\Users\asus\captions.ass"),
            overlays_path=Path(r"C:\Users\asus\overlays.ass"),
        )
        self.assertIn(r"ass='C\:/Users/asus/overlays.ass',ass='C\:/Users/asus/captions.ass',format=yuv420p[vout]", fc)


if __name__ == "__main__":
    unittest.main()
