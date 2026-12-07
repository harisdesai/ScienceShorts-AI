"""Deterministic unit tests for AudioMixConfig and AudioMixer using mocked subprocess."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio import AudioMixConfig, AudioMixError, AudioMixer  # noqa: E402
from src.audio.mixer import build_music_duck_filter, parse_loudnorm_json  # noqa: E402

PASS1_STDERR = """
[Parsed_loudnorm_0 @ 000001]
{
    "input_i" : "-19.50",
    "input_tp" : "-3.20",
    "input_lra" : "4.80",
    "input_thresh" : "-30.10",
    "output_i" : "-14.00",
    "output_tp" : "-1.00",
    "output_lra" : "4.50",
    "output_thresh" : "-24.50",
    "normalization_type" : "dynamic",
    "target_offset" : "0.00"
}
"""

PASS2_STDERR = """
[Parsed_loudnorm_0 @ 000001]
{
    "input_i" : "-19.50",
    "input_tp" : "-3.20",
    "input_lra" : "4.80",
    "input_thresh" : "-30.10",
    "output_i" : "-14.02",
    "output_tp" : "-1.05",
    "output_lra" : "4.40",
    "output_thresh" : "-24.40",
    "normalization_type" : "linear",
    "target_offset" : "0.00"
}
"""


class TestAudioMixer(unittest.TestCase):
    def test_config_defaults_and_validation(self) -> None:
        cfg = AudioMixConfig()
        self.assertEqual(cfg.music_volume, 0.12)
        self.assertEqual(cfg.target_lufs, -14.0)
        self.assertEqual(cfg.target_tp, -1.0)

        with self.assertRaises(ValueError):
            AudioMixConfig(music_volume=1.5)
        with self.assertRaises(ValueError):
            AudioMixConfig(duck_threshold=0.0)
        with self.assertRaises(ValueError):
            AudioMixConfig(target_lufs=0.0)
        with self.assertRaises(ValueError):
            AudioMixConfig(target_tp=1.0)

    def test_build_music_duck_filter_and_loudnorm_parse(self) -> None:
        fc = build_music_duck_filter(34.867, AudioMixConfig())
        self.assertIn("atrim=0:34.867", fc)
        self.assertIn("volume=0.1200", fc)
        self.assertIn("afade=t=in:st=0:d=1.000", fc)
        self.assertIn("afade=t=out:st=33.367:d=1.500", fc)
        self.assertIn("sidechaincompress=", fc)
        self.assertIn("amix=inputs=2:duration=first:dropout_transition=0:normalize=0", fc)

        parsed = parse_loudnorm_json(PASS2_STDERR)
        self.assertEqual(parsed["output_i"], "-14.02")
        self.assertEqual(parsed["output_tp"], "-1.05")

    def test_mix_with_music_and_narration_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            in_mp4 = root / "captioned.mp4"
            in_mp4.write_bytes(b"FAKE_VIDEO")
            music_mp3 = root / "bg.mp3"
            music_mp3.write_bytes(b"FAKE_MP3")
            out_mp4 = root / "final.mp4"

            commands: list[list[str]] = []

            def fake_run(args, capture_output=True, text=True, timeout=None, check=False):  # type: ignore[no-untyped-def]
                commands.append(list(args))
                exe = args[0]
                if exe in ("ffmpeg", "ffprobe") and "-version" in args:
                    return subprocess.CompletedProcess(args, 0, stdout="ok", stderr="")
                if exe == "ffprobe":
                    probe = {
                        "format": {"duration": "34.867"},
                        "streams": [
                            {
                                "codec_type": "video",
                                "codec_name": "h264",
                                "width": 1080,
                                "height": 1920,
                                "r_frame_rate": "30/1",
                                "pix_fmt": "yuv420p",
                            },
                            {"codec_type": "audio", "codec_name": "aac"},
                        ],
                    }
                    return subprocess.CompletedProcess(args, 0, stdout=json.dumps(probe), stderr="")
                if "-f" in args and "null" in args:
                    return subprocess.CompletedProcess(args, 0, stdout="", stderr=PASS1_STDERR)
                if "premix.wav" in str(args[-1]):
                    Path(args[-1]).write_bytes(b"RIFFpremix")
                    return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
                out_file = Path(args[-1])
                out_file.parent.mkdir(parents=True, exist_ok=True)
                out_file.write_bytes(b"FINAL_MP4")
                return subprocess.CompletedProcess(args, 0, stdout="", stderr=PASS2_STDERR)

            with patch("subprocess.run", side_effect=fake_run):
                mixer = AudioMixer()
                res = mixer.mix(in_mp4, out_mp4, music_path=music_mp3)

                self.assertTrue(res.music_applied)
                self.assertEqual(res.integrated_lufs, -14.02)
                self.assertEqual(res.true_peak_dbtp, -1.05)
                self.assertEqual(res.duration_drift, 0.0)
                self.assertTrue(out_mp4.exists())

                pass2_cmds = [c for c in commands if "linear=true" in " ".join(c)]
                self.assertEqual(len(pass2_cmds), 1)
                self.assertIn("-c:v", pass2_cmds[0])
                self.assertIn("copy", pass2_cmds[0])

                # Narration-only normalization
                out_narr = root / "narr_only.mp4"
                res_narr = mixer.mix(in_mp4, out_narr, music_path=None)
                self.assertFalse(res_narr.music_applied)
                self.assertTrue(out_narr.exists())

    def test_validation_and_preserves_previous_output_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            in_mp4 = root / "captioned.mp4"
            in_mp4.write_bytes(b"FAKE_VIDEO")
            bad_music = root / "bg.ogg"
            bad_music.write_bytes(b"OGG")
            out_mp4 = root / "final.mp4"
            out_mp4.write_bytes(b"PREVIOUS_GOOD_FINAL")

            mixer = AudioMixer()
            with self.assertRaises(AudioMixError):
                mixer.mix(in_mp4, out_mp4, music_path=bad_music)
            self.assertEqual(out_mp4.read_bytes(), b"PREVIOUS_GOOD_FINAL")

            with self.assertRaises(AudioMixError):
                mixer.mix(root / "missing.mp4", out_mp4)
            self.assertEqual(out_mp4.read_bytes(), b"PREVIOUS_GOOD_FINAL")


if __name__ == "__main__":
    unittest.main()
