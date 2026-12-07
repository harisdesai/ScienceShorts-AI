"""Deterministic unit tests for procedural ambient audio and SFX synthesis."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio import (  # noqa: E402
    SUPPORTED_SFX_TYPES,
    SoundDesignError,
    generate_ambient_bed,
    render_soundtrack_bed,
    save_sfx_manifest,
    synthesize_sfx,
    validate_sfx_manifest,
)


class TestSoundDesign(unittest.TestCase):
    def test_ambient_bed_and_all_sfx_types(self) -> None:
        bed = generate_ambient_bed(5.0, sample_rate=44100, seed=42)
        self.assertEqual(bed.shape, (220500, 2))
        self.assertLess(float(np.max(np.abs(bed))), 0.7)
        # Calm fade-in and fade-out
        self.assertAlmostEqual(float(np.max(np.abs(bed[:10]))), 0.0, places=3)
        self.assertAlmostEqual(float(np.max(np.abs(bed[-10:]))), 0.0, places=3)

        for sfx_type in SUPPORTED_SFX_TYPES:
            arr = synthesize_sfx(sfx_type, 1.0, sample_rate=44100, seed=1)
            self.assertEqual(arr.shape, (44100, 2))
            self.assertLessEqual(float(np.max(np.abs(arr))), 0.8)

        with self.assertRaises(SoundDesignError):
            synthesize_sfx("laser_beep", 1.0)

    def test_sfx_manifest_rendering_and_disable_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            manifest = {
                "script_id": "earth_test",
                "enable_music": True,
                "enable_sfx": True,
                "ambient": {"enabled": True, "seed": 42},
                "effects": [
                    {"sfx_id": "open", "sfx_type": "impact", "timestamp": 0.05, "duration": 1.2, "volume": 0.4, "enabled": True},
                    {"sfx_id": "muted", "sfx_type": "whoosh", "timestamp": 2.0, "duration": 0.5, "volume": 0.5, "enabled": False},
                ],
            }
            m_path = save_sfx_manifest(manifest, root / "sfx_manifest.json")
            out_wav = render_soundtrack_bed(m_path, root / "bed.wav", total_duration=4.0)
            self.assertIsNotNone(out_wav)
            data, sr = sf.read(str(out_wav), dtype="float32")
            self.assertEqual(sr, 44100)
            self.assertEqual(data.shape, (176400, 2))
            self.assertLessEqual(float(np.max(np.abs(data))), 0.9)

            # Disabling both music and sfx returns None
            disabled = {
                "script_id": "earth_test",
                "enable_music": False,
                "enable_sfx": False,
                "ambient": {"enabled": False},
                "effects": [],
            }
            d_path = save_sfx_manifest(disabled, root / "disabled.json")
            self.assertIsNone(render_soundtrack_bed(d_path, root / "none.wav", total_duration=4.0))

    def test_manifest_validation_rejects_invalid_values(self) -> None:
        with self.assertRaises(SoundDesignError):
            validate_sfx_manifest({"effects": [{"sfx_type": "impact", "timestamp": -1.0, "duration": 1.0}]})
        with self.assertRaises(SoundDesignError):
            validate_sfx_manifest({"effects": [{"sfx_type": "impact", "timestamp": 0.0, "duration": 0.0}]})
        with self.assertRaises(SoundDesignError):
            validate_sfx_manifest({"effects": [{"sfx_type": "impact", "timestamp": 0.0, "duration": 1.0, "volume": 1.5}]})


if __name__ == "__main__":
    unittest.main()
