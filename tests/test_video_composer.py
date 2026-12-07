"""Deterministic unit tests for FFmpegClient and VideoComposer using mocked subprocess."""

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

from src.video import (  # noqa: E402
    FFmpegClient,
    FFmpegNotFoundError,
    TransitionConfig,
    VideoComposer,
    VideoCompositionError,
    build_ken_burns_filter,
    build_xfade_filter_complex,
    escape_ffmpeg_filter_path,
)
from src.video.transitions import build_multishot_xfade_filter_complex  # noqa: E402


def _write_manifests(
    root: Path,
    *,
    audio_script_id: str = "test_short",
    image_script_id: str = "test_short",
    audio_scene_ids: list[int] | None = None,
    image_scene_ids: list[int] | None = None,
    durations: list[float] | None = None,
) -> tuple[Path, Path]:
    a_ids = audio_scene_ids or [1, 2]
    i_ids = image_scene_ids or [1, 2]
    durs = durations or [5.0, 6.0]

    audio_dir = root / "audio"
    image_dir = root / "images"
    audio_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    a_scenes = []
    for sid, dur in zip(a_ids, durs):
        wav = audio_dir / f"scene_{sid:02d}.wav"
        wav.write_bytes(b"RIFFwav")
        a_scenes.append(
            {
                "scene_id": sid,
                "audio_path": str(wav),
                "duration": dur,
                "start_time": 0.0,
                "end_time": dur,
            }
        )

    i_scenes = []
    for sid in i_ids:
        png = image_dir / f"scene_{sid:02d}.png"
        png.write_bytes(b"\x89PNGpng")
        i_scenes.append(
            {
                "scene_id": sid,
                "image_path": str(png),
                "prompt": f"Scene {sid}",
                "seed": 100 + sid,
                "width": 512,
                "height": 896,
                "generation_time": 1.0,
            }
        )

    a_manifest = audio_dir / "audio_manifest.json"
    i_manifest = image_dir / "image_manifest.json"
    a_manifest.write_text(json.dumps({"script_id": audio_script_id, "scenes": a_scenes}), encoding="utf-8")
    i_manifest.write_text(json.dumps({"script_id": image_script_id, "scenes": i_scenes}), encoding="utf-8")
    return a_manifest, i_manifest


class TestVideoComposer(unittest.TestCase):
    def test_compose_success_nvenc_and_aspect_crop_args(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            a_manifest, i_manifest = _write_manifests(root, durations=[5.0, 6.0])
            commands: list[list[str]] = []

            def fake_run(args, capture_output=True, text=True, timeout=None, check=False):  # type: ignore[no-untyped-def]
                commands.append(list(args))
                exe = args[0]
                if exe == "ffmpeg" and "-encoders" in args:
                    return subprocess.CompletedProcess(args, 0, stdout=" V..... h264_nvenc\n V..... libx264\n", stderr="")
                if exe == "ffmpeg" and "-version" in args:
                    return subprocess.CompletedProcess(args, 0, stdout="ffmpeg 9.1", stderr="")
                if exe == "ffprobe" and "-version" in args:
                    return subprocess.CompletedProcess(args, 0, stdout="ffprobe 9.1", stderr="")
                if exe == "ffmpeg" and "-f" in args and "null" in args:
                    return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
                if exe == "ffmpeg":
                    out_file = Path(args[-1])
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                    out_file.write_bytes(b"FAKE_MP4_DATA")
                    return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
                if exe == "ffprobe":
                    probe = {
                        "format": {"duration": "11.020"},
                        "streams": [
                            {
                                "codec_type": "video",
                                "codec_name": "h264",
                                "width": 1080,
                                "height": 1920,
                                "r_frame_rate": "30/1",
                                "pix_fmt": "yuv420p",
                            },
                            {
                                "codec_type": "audio",
                                "codec_name": "aac",
                            },
                        ],
                    }
                    return subprocess.CompletedProcess(args, 0, stdout=json.dumps(probe), stderr="")
                raise AssertionError(f"Unexpected command: {args}")

            with patch("subprocess.run", side_effect=fake_run):
                composer = VideoComposer(output_root=root / "videos")
                result = composer.compose(a_manifest, i_manifest, enable_transitions=False)

            self.assertTrue(result.output_path.exists())
            self.assertEqual(result.script_id, "test_short")
            self.assertEqual(result.width, 1080)
            self.assertEqual(result.height, 1920)
            self.assertEqual(result.fps, 30.0)
            self.assertEqual(result.encoder, "h264_nvenc")
            self.assertEqual(result.duration, 11.02)
            self.assertEqual(result.file_size_bytes, len(b"FAKE_MP4_DATA"))

            segment_cmds = [c for c in commands if "-vf" in c]
            self.assertEqual(len(segment_cmds), 2)
            self.assertIn("zoompan=", " ".join(segment_cmds[0]))
            self.assertIn("scale=2160:3840:force_original_aspect_ratio=increase,crop=2160:3840", " ".join(segment_cmds[0]))
            self.assertEqual(result.scene_animations, ("zoom_in", "pan_right"))

    def test_libx264_fallback_when_nvenc_unavailable_and_logs_reason(self) -> None:
        def fake_run(args, capture_output=True, text=True, timeout=None, check=False):  # type: ignore[no-untyped-def]
            if "-encoders" in args:
                return subprocess.CompletedProcess(args, 0, stdout=" V..... libx264\n", stderr="")
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

        with patch("subprocess.run", side_effect=fake_run):
            client = FFmpegClient()
            with self.assertLogs("src.video.ffmpeg_client", level="WARNING") as logs:
                self.assertEqual(client.select_video_encoder(), "libx264")
            self.assertTrue(any("not listed" in msg for msg in logs.output))

    def test_libx264_fallback_when_nvenc_probe_fails_and_logs_reason(self) -> None:
        seen_probe_args: list[list[str]] = []

        def fake_run(args, capture_output=True, text=True, timeout=None, check=False):  # type: ignore[no-untyped-def]
            if "-encoders" in args:
                return subprocess.CompletedProcess(args, 0, stdout=" V..... h264_nvenc\n V..... libx264\n", stderr="")
            seen_probe_args.append(list(args))
            return subprocess.CompletedProcess(args, 1, stdout="", stderr="No NVENC capable devices found")

        with patch("subprocess.run", side_effect=fake_run):
            client = FFmpegClient()
            with self.assertLogs("src.video.ffmpeg_client", level="WARNING") as logs:
                self.assertEqual(client.select_video_encoder(), "libx264")
            self.assertEqual(len(seen_probe_args), 1)
            self.assertIn("color=c=black:s=256x256:d=0.1", seen_probe_args[0])
            self.assertTrue(any("No NVENC capable devices found" in msg for msg in logs.output))

    def test_manifest_validation_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            a1, i1 = _write_manifests(root / "m1", audio_script_id="a", image_script_id="b")
            composer = VideoComposer(output_root=root / "videos")
            with self.assertRaises(VideoCompositionError) as ctx:
                composer.compose(a1, i1)
            self.assertIn("script_id mismatch", str(ctx.exception))

            a2, i2 = _write_manifests(root / "m2", audio_scene_ids=[1, 2], image_scene_ids=[2, 1])
            with self.assertRaises(VideoCompositionError) as ctx2:
                composer.compose(a2, i2)
            self.assertIn("Scene ID mismatch", str(ctx2.exception))

    def test_preserves_previous_output_on_failure_and_handles_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            a_manifest, i_manifest = _write_manifests(root, durations=[5.0, 6.0])
            videos_root = root / "videos"
            existing_dir = videos_root / "test_short"
            existing_dir.mkdir(parents=True, exist_ok=True)
            existing_mp4 = existing_dir / "test_short.mp4"
            existing_mp4.write_bytes(b"PREVIOUS_GOOD_VIDEO")

            def fail_on_concat(args, capture_output=True, text=True, timeout=None, check=False):  # type: ignore[no-untyped-def]
                if "-version" in args or "-encoders" in args:
                    return subprocess.CompletedProcess(args, 0, stdout="ok", stderr="")
                if "-f" in args and "concat" in args:
                    raise subprocess.TimeoutExpired(cmd=args, timeout=120.0)
                out_file = Path(args[-1])
                out_file.parent.mkdir(parents=True, exist_ok=True)
                out_file.write_bytes(b"SEG")
                return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

            with patch("subprocess.run", side_effect=fail_on_concat):
                composer = VideoComposer(output_root=videos_root)
                with self.assertRaises(VideoCompositionError) as ctx:
                    composer.compose(a_manifest, i_manifest, enable_transitions=False)
                self.assertIn("timed out", str(ctx.exception))

            # Existing good MP4 must remain untouched, and no staging dirs left behind
            self.assertEqual(existing_mp4.read_bytes(), b"PREVIOUS_GOOD_VIDEO")
            self.assertEqual([p.name for p in videos_root.iterdir()], ["test_short"])

    def test_missing_ffmpeg_binary(self) -> None:
        with patch("subprocess.run", side_effect=FileNotFoundError("ffmpeg not found")):
            client = FFmpegClient()
            with self.assertRaises(FFmpegNotFoundError):
                client.check_availability()

    def test_escape_ffmpeg_filter_path_windows_and_special_chars(self) -> None:
        escaped = escape_ffmpeg_filter_path(r"C:\Users\asus\My [Subs]\it's\captions.ass")
        self.assertEqual(escaped, r"C\:/Users/asus/My \[Subs\]/it\'s/captions.ass")

    def test_subtitles_integration_with_and_without_transitions(self) -> None:
        fc = build_xfade_filter_complex(
            [5.0, 6.0],
            TransitionConfig("crossfade", 0.25),
            subtitles_path=Path(r"C:\Users\asus\captions.ass"),
        )
        self.assertIn(r"[vout_raw]ass='C\:/Users/asus/captions.ass',format=yuv420p[vout]", fc)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            a_manifest, i_manifest = _write_manifests(root, durations=[5.0, 6.0])
            ass_file = root / "captions.ass"
            ass_file.write_text("[Script Info]\n", encoding="utf-8")

            commands: list[list[str]] = []

            def fake_run(args, capture_output=True, text=True, timeout=None, check=False):  # type: ignore[no-untyped-def]
                commands.append(list(args))
                exe = args[0]
                if exe == "ffmpeg" and "-encoders" in args:
                    return subprocess.CompletedProcess(args, 0, stdout=" V..... libx264\n", stderr="")
                if exe == "ffmpeg" and "-version" in args:
                    return subprocess.CompletedProcess(args, 0, stdout="ok", stderr="")
                if exe == "ffprobe" and "-version" in args:
                    return subprocess.CompletedProcess(args, 0, stdout="ok", stderr="")
                if exe == "ffmpeg":
                    out_file = Path(args[-1])
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                    out_file.write_bytes(b"FAKE_CAPTIONED_MP4")
                    return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
                if exe == "ffprobe":
                    probe = {
                        "format": {"duration": "11.000"},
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
                raise AssertionError(f"Unexpected command: {args}")

            with patch("subprocess.run", side_effect=fake_run):
                composer = VideoComposer(output_root=root / "videos")
                res = composer.compose(
                    a_manifest,
                    i_manifest,
                    enable_transitions=False,
                    subtitles_path=ass_file,
                )
                self.assertTrue(res.subtitles_applied)
                concat_cmds = [c for c in commands if "concat" in c]
                self.assertEqual(len(concat_cmds), 1)
                self.assertIn("-c:a", concat_cmds[0])
                self.assertIn("copy", concat_cmds[0])
                self.assertTrue(any("ass='" in arg for arg in concat_cmds[0]))

                # Missing subtitles file raises VideoCompositionError
                with self.assertRaises(VideoCompositionError):
                    composer.compose(a_manifest, i_manifest, subtitles_path=root / "missing.ass")

    def test_multishot_contain_pad_transitions_and_attributions(self) -> None:
        vf_pad, uses_zp = build_ken_burns_filter(
            "zoom_in",
            duration=2.5,
            fit_mode="contain_pad",
        )
        self.assertTrue(uses_zp)
        self.assertIn("force_original_aspect_ratio=decrease", vf_pad)
        self.assertIn("pad=2160:3840", vf_pad)
        self.assertIn("1+0.06*", vf_pad)

        fc = build_multishot_xfade_filter_complex(
            [1, 1, 2, 2],
            [5.0, 6.0],
            TransitionConfig("crossfade", 0.25),
            subtitles_path=Path(r"C:\Users\asus\captions.ass"),
        )
        self.assertIn("[sv0][sv1]concat=n=2:v=1:a=0[scenev0]", fc)
        self.assertIn("[sv2][sv3]concat=n=2:v=1:a=0[scenev1]", fc)
        self.assertIn("[scenev0][scenev1]xfade=transition=fade:duration=0.250:offset=5.000[vout_raw]", fc)
        self.assertIn("[4:a][5:a]concat=n=2:v=0:a=1[aout]", fc)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            a_manifest, _ = _write_manifests(root, durations=[5.0, 6.0])
            shots_dir = root / "shots"
            shots_dir.mkdir()
            s1 = shots_dir / "shot_01.jpg"
            s2 = shots_dir / "shot_02.png"
            s3 = shots_dir / "shot_03.webp"
            s1.write_bytes(b"JPG")
            s2.write_bytes(b"PNG")
            s3.write_bytes(b"WEBP")

            shot_manifest = root / "shot_manifest.json"
            shot_manifest.write_text(
                json.dumps(
                    {
                        "script_id": "test_short",
                        "shots": [
                            {"shot_id": 1, "scene_id": 1, "duration": 2.5, "camera_movement": "zoom_in", "fit_mode": "contain_pad"},
                            {"shot_id": 2, "scene_id": 1, "duration": 2.5, "camera_movement": "zoom_out", "fit_mode": "crop"},
                            {"shot_id": 3, "scene_id": 2, "duration": 6.0, "camera_movement": "static", "fit_mode": "crop"},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            shot_img_manifest = root / "shot_image_manifest.json"
            shot_img_manifest.write_text(
                json.dumps(
                    {
                        "script_id": "test_short",
                        "shots": [
                            {
                                "shot_id": 1,
                                "source_type": "remote_image",
                                "source_url": "https://science.nasa.gov/earth.jpg",
                                "credit": "NASA",
                                "license": "NASA Media Usage Guidelines",
                                "fit_mode": "contain_pad",
                                "image_path": str(s1),
                            },
                            {"shot_id": 2, "source_type": "ai_generated", "fit_mode": "crop", "image_path": str(s2)},
                            {"shot_id": 3, "source_type": "ai_generated", "fit_mode": "crop", "image_path": str(s3)},
                        ],
                    }
                ),
                encoding="utf-8",
            )

            seen_durations: list[str] = []

            def fake_run(args, capture_output=True, text=True, timeout=None, check=False):  # type: ignore[no-untyped-def]
                exe = args[0]
                if exe in ("ffmpeg", "ffprobe") and "-version" in args:
                    return subprocess.CompletedProcess(args, 0, stdout="ok", stderr="")
                if exe == "ffmpeg" and "-encoders" in args:
                    return subprocess.CompletedProcess(args, 0, stdout=" V..... libx264\n", stderr="")
                if exe == "ffmpeg":
                    if "-t" in args:
                        seen_durations.append(args[args.index("-t") + 1])
                    out_file = Path(args[-1])
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                    out_file.write_bytes(b"MULTI_MP4")
                    return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
                if exe == "ffprobe":
                    probe = {
                        "format": {"duration": "11.000"},
                        "streams": [
                            {"codec_type": "video", "codec_name": "h264", "width": 1080, "height": 1920, "r_frame_rate": "30/1", "pix_fmt": "yuv420p"},
                            {"codec_type": "audio", "codec_name": "aac"},
                        ],
                    }
                    return subprocess.CompletedProcess(args, 0, stdout=json.dumps(probe), stderr="")
                raise AssertionError(f"Unexpected command: {args}")

            with patch("subprocess.run", side_effect=fake_run):
                composer = VideoComposer(output_root=root / "videos")
                res = composer.compose_multishot(a_manifest, shot_manifest, shot_img_manifest)

            self.assertEqual(seen_durations, ["2.500", "2.750", "6.000"])
            self.assertEqual(len(res.attributions), 1)
            self.assertEqual(res.attributions[0]["credit"], "NASA")


if __name__ == "__main__":
    unittest.main()
