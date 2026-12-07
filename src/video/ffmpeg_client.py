"""Standard-library subprocess wrapper for FFmpeg and FFprobe."""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from typing import Any

from src.video.animations import AnimationConfig, build_ken_burns_filter
from src.video.transitions import (
    TransitionConfig,
    build_multishot_xfade_filter_complex,
    build_xfade_filter_complex,
    escape_ffmpeg_filter_path,
)

logger = logging.getLogger(__name__)


class FFmpegError(Exception):
    """Base exception for FFmpeg/FFprobe errors."""


class FFmpegNotFoundError(FFmpegError):
    """Raised when ffmpeg or ffprobe binaries are not available."""


class FFmpegTimeoutError(FFmpegError):
    """Raised when an ffmpeg or ffprobe subprocess exceeds its timeout."""


class FFmpegExecutionError(FFmpegError):
    """Raised when an ffmpeg or ffprobe subprocess exits with an error."""


class FFmpegClient:
    """Runs FFmpeg and FFprobe commands via subprocess argument lists."""

    def __init__(
        self,
        ffmpeg_bin: str = "ffmpeg",
        ffprobe_bin: str = "ffprobe",
        timeout: float = 120.0,
    ) -> None:
        self.ffmpeg_bin = ffmpeg_bin
        self.ffprobe_bin = ffprobe_bin
        self.timeout = timeout

    def _run(
        self,
        args: list[str],
        *,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        effective_timeout = self.timeout if timeout is None else timeout
        try:
            proc = subprocess.run(
                args,
                capture_output=True,
                text=True,
                timeout=effective_timeout,
                check=False,
            )
        except FileNotFoundError as exc:
            raise FFmpegNotFoundError(f"Executable not found: {args[0]}") from exc
        except subprocess.TimeoutExpired as exc:
            raise FFmpegTimeoutError(
                f"Command timed out after {effective_timeout}s: {' '.join(args[:4])}"
            ) from exc
        except OSError as exc:
            raise FFmpegExecutionError(f"Failed to run {args[0]}: {exc}") from exc

        if proc.returncode != 0:
            stderr = (proc.stderr or "").strip()
            tail = stderr[-500:] if len(stderr) > 500 else stderr
            raise FFmpegExecutionError(
                f"Command failed (exit {proc.returncode}): {' '.join(args[:4])}: {tail}"
            )
        return proc

    def check_availability(self) -> None:
        """Verify that both ffmpeg and ffprobe are executable."""
        self._run([self.ffmpeg_bin, "-version"], timeout=10.0)
        self._run([self.ffprobe_bin, "-version"], timeout=10.0)

    def select_video_encoder(self) -> str:
        """Prefer h264_nvenc if available and functional, otherwise fall back to libx264."""
        proc = self._run([self.ffmpeg_bin, "-hide_banner", "-encoders"], timeout=10.0)
        if "h264_nvenc" not in (proc.stdout or ""):
            logger.warning(
                "CPU fallback to libx264: 'h264_nvenc' is not listed by '%s -encoders'.",
                self.ffmpeg_bin,
            )
            return "libx264"

        try:
            self._run(
                [
                    self.ffmpeg_bin,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=black:s=256x256:d=0.1",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:v",
                    "h264_nvenc",
                    "-f",
                    "null",
                    "-",
                ],
                timeout=15.0,
            )
            return "h264_nvenc"
        except FFmpegError as exc:
            logger.warning("CPU fallback to libx264: h264_nvenc probe failed: %s", exc)
            return "libx264"

    def render_scene_segment(
        self,
        image_path: Path | str,
        audio_path: Path | str,
        output_path: Path | str,
        *,
        duration: float,
        width: int = 1080,
        height: int = 1920,
        fps: int = 30,
        video_encoder: str = "libx264",
        animation: str = "static",
        animation_config: AnimationConfig | None = None,
    ) -> None:
        """Render one scene MP4 segment from a still image and WAV narration."""
        vf, uses_zoompan = build_ken_burns_filter(
            animation,
            duration=duration,
            width=width,
            height=height,
            fps=fps,
            config=animation_config,
        )
        args = [
            self.ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
        ]
        if not uses_zoompan:
            args.extend(["-loop", "1"])
        args.extend(
            [
                "-i",
                str(image_path),
                "-i",
                str(audio_path),
                "-vf",
                vf,
                "-r",
                str(fps),
                "-c:v",
                video_encoder,
                "-pix_fmt",
                "yuv420p",
                "-color_range",
                "tv",
                "-c:a",
                "aac",
                "-ar",
                "44100",
                "-ac",
                "2",
                "-b:a",
                "192k",
                "-t",
                f"{duration:.3f}",
                "-movflags",
                "+faststart",
                str(output_path),
            ]
        )
        self._run(args)

    def render_visual_segment(
        self,
        image_path: Path | str,
        output_path: Path | str,
        *,
        duration: float,
        width: int = 1080,
        height: int = 1920,
        fps: int = 30,
        video_encoder: str = "libx264",
        animation: str = "static",
        animation_config: AnimationConfig | None = None,
        fit_mode: str = "crop",
    ) -> None:
        """Render one video-only scene/shot segment with Ken Burns animation."""
        vf, uses_zoompan = build_ken_burns_filter(
            animation,
            duration=duration,
            width=width,
            height=height,
            fps=fps,
            config=animation_config,
            fit_mode=fit_mode,
        )
        args = [
            self.ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
        ]
        if not uses_zoompan:
            args.extend(["-loop", "1"])
        args.extend(
            [
                "-i",
                str(image_path),
                "-vf",
                vf,
                "-r",
                str(fps),
                "-c:v",
                video_encoder,
                "-pix_fmt",
                "yuv420p",
                "-color_range",
                "tv",
                "-an",
                "-t",
                f"{duration:.3f}",
                str(output_path),
            ]
        )
        self._run(args)

    def compose_with_transitions(
        self,
        video_segments: list[Path],
        audio_paths: list[Path],
        output_path: Path | str,
        *,
        audio_durations: list[float],
        transition_config: TransitionConfig,
        fps: int = 30,
        video_encoder: str = "libx264",
        subtitles_path: Path | str | None = None,
    ) -> None:
        """Apply visual xfade transitions (and optional ASS subtitles) while concatenating audio."""
        filter_complex = build_xfade_filter_complex(
            audio_durations,
            transition_config,
            subtitles_path=subtitles_path,
        )
        args = [
            self.ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
        ]
        for seg in video_segments:
            args.extend(["-i", str(seg)])
        for audio in audio_paths:
            args.extend(["-i", str(audio)])
        args.extend(
            [
                "-filter_complex",
                filter_complex,
                "-map",
                "[vout]",
                "-map",
                "[aout]",
                "-r",
                str(fps),
                "-c:v",
                video_encoder,
                "-pix_fmt",
                "yuv420p",
                "-color_range",
                "tv",
                "-c:a",
                "aac",
                "-ar",
                "44100",
                "-ac",
                "2",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(output_path),
            ]
        )
        self._run(args)

    def concat_segments(
        self,
        segment_paths: list[Path],
        output_path: Path | str,
        concat_list_path: Path | str,
        *,
        subtitles_path: Path | str | None = None,
        video_encoder: str = "libx264",
    ) -> None:
        """Concatenate rendered scene MP4 segments into a single MP4, optionally burning ASS."""
        list_file = Path(concat_list_path)
        lines = [
            f"file '{Path(seg).resolve().as_posix()}'"
            for seg in segment_paths
        ]
        list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

        args = [
            self.ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_file),
        ]
        if subtitles_path is not None:
            escaped_ass = escape_ffmpeg_filter_path(subtitles_path)
            args.extend(
                [
                    "-vf",
                    f"ass='{escaped_ass}',format=yuv420p",
                    "-c:v",
                    video_encoder,
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "copy",
                ]
            )
        else:
            args.extend(["-c", "copy"])

        args.extend(["-movflags", "+faststart", str(output_path)])
        self._run(args)

    def compose_multishot_with_transitions(
        self,
        shot_segments: list[Path],
        audio_paths: list[Path],
        output_path: Path | str,
        *,
        shot_scene_ids: list[Any],
        scene_audio_durations: list[float],
        transition_config: TransitionConfig,
        fps: int = 30,
        video_encoder: str = "libx264",
        subtitles_path: Path | str | None = None,
        overlays_path: Path | str | None = None,
    ) -> None:
        """Concatenate intra-scene shots cleanly, apply xfade at scene boundaries, and keep audio continuous."""
        filter_complex = build_multishot_xfade_filter_complex(
            shot_scene_ids,
            scene_audio_durations,
            transition_config,
            subtitles_path=subtitles_path,
            overlays_path=overlays_path,
        )
        args = [self.ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-y"]
        for seg in shot_segments:
            args.extend(["-i", str(seg)])
        for audio in audio_paths:
            args.extend(["-i", str(audio)])
        args.extend(
            [
                "-filter_complex",
                filter_complex,
                "-map",
                "[vout]",
                "-map",
                "[aout]",
                "-r",
                str(fps),
                "-c:v",
                video_encoder,
                "-pix_fmt",
                "yuv420p",
                "-color_range",
                "tv",
                "-c:a",
                "aac",
                "-ar",
                "44100",
                "-ac",
                "2",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(output_path),
            ]
        )
        self._run(args)

    def probe_video(self, video_path: Path | str) -> dict[str, Any]:
        """Inspect final video metadata using ffprobe JSON output."""
        args = [
            self.ffprobe_bin,
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,codec_name,width,height,r_frame_rate,pix_fmt",
            "-of",
            "json",
            str(video_path),
        ]
        proc = self._run(args, timeout=15.0)
        try:
            data = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise FFmpegExecutionError(f"Invalid ffprobe JSON output: {exc}") from exc

        streams = data.get("streams", [])
        video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
        audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
        if not video_stream or not audio_stream:
            raise FFmpegExecutionError(
                f"Expected both video and audio streams in {video_path}, got {streams}"
            )

        rate_str = str(video_stream.get("r_frame_rate", "0/1"))
        fps = 0.0
        if "/" in rate_str:
            num, den = rate_str.split("/", 1)
            if float(den) > 0:
                fps = round(float(num) / float(den), 3)
        else:
            fps = round(float(rate_str), 3)

        duration = float(data.get("format", {}).get("duration", 0.0))
        return {
            "width": int(video_stream.get("width", 0)),
            "height": int(video_stream.get("height", 0)),
            "fps": fps,
            "video_codec": str(video_stream.get("codec_name", "")),
            "pix_fmt": str(video_stream.get("pix_fmt", "")),
            "audio_codec": str(audio_stream.get("codec_name", "")),
            "duration": round(duration, 3),
        }
