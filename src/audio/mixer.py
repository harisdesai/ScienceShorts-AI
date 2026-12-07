"""FFmpeg background music mixing, sidechain ducking, and two-pass loudness normalization."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.audio.audio_config import SUPPORTED_MUSIC_EXTENSIONS, AudioMixConfig
from src.audio.sound_design import SoundDesignError, render_soundtrack_bed
from src.video.ffmpeg_client import FFmpegClient, FFmpegError

MAX_DURATION_DRIFT_SECONDS = 0.1


class AudioMixError(Exception):
    """Raised when audio mixing, normalization, or verification fails."""


@dataclass(frozen=True)
class AudioMixResult:
    """Metadata and loudness measurements from final audio mixing."""

    output_path: Path
    duration: float
    duration_drift: float
    integrated_lufs: float
    true_peak_dbtp: float
    music_applied: bool
    processing_time: float


def parse_loudnorm_json(stderr_text: str) -> dict[str, Any]:
    """Extract the JSON statistics block emitted by FFmpeg's loudnorm filter."""
    matches = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr_text, flags=re.DOTALL)
    if not matches:
        raise AudioMixError("FFmpeg loudnorm output missing JSON statistics")
    try:
        parsed = json.loads(matches[-1])
    except json.JSONDecodeError as exc:
        raise AudioMixError(f"Failed to parse loudnorm JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise AudioMixError("Parsed loudnorm output is not a JSON object")
    return parsed


def build_music_duck_filter(video_duration: float, config: AudioMixConfig) -> str:
    """Build filter_complex for looping, fading, sidechain-ducking, and mixing music."""
    if video_duration <= 0:
        raise AudioMixError(f"video_duration must be positive, got {video_duration}")

    fade_in = min(config.fade_in_seconds, video_duration / 2.0)
    fade_out = min(config.fade_out_seconds, video_duration / 2.0)
    fade_out_start = max(0.0, round(video_duration - fade_out, 3))
    sr = config.audio_sample_rate

    return (
        f"[0:a]aformat=sample_rates={sr}:channel_layouts=stereo,asplit=2[narr_mix][narr_sc];"
        f"[1:a]aformat=sample_rates={sr}:channel_layouts=stereo,"
        f"atrim=0:{video_duration:.3f},asetpts=PTS-STARTPTS,"
        f"volume={config.music_volume:.4f},"
        f"afade=t=in:st=0:d={fade_in:.3f},"
        f"afade=t=out:st={fade_out_start:.3f}:d={fade_out:.3f}[music_faded];"
        f"[music_faded][narr_sc]sidechaincompress="
        f"threshold={config.duck_threshold}:ratio={config.duck_ratio}:"
        f"attack={config.duck_attack_ms}:release={config.duck_release_ms}[music_ducked];"
        f"[narr_mix][music_ducked]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[aout]"
    )


class AudioMixer:
    """Mixes optional ducked background music and applies two-pass loudnorm without re-encoding video."""

    def __init__(
        self,
        ffmpeg_client: FFmpegClient | None = None,
        config: AudioMixConfig | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.ffmpeg_client = ffmpeg_client or FFmpegClient(timeout=timeout)
        self.config = config or AudioMixConfig()
        self.timeout = timeout

    def _run_ffmpeg(self, args: list[str]) -> subprocess.CompletedProcess[str]:
        try:
            proc = subprocess.run(
                args,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                check=False,
            )
        except FileNotFoundError as exc:
            raise AudioMixError(f"Executable not found: {args[0]}") from exc
        except subprocess.TimeoutExpired as exc:
            raise AudioMixError(
                f"FFmpeg audio command timed out after {self.timeout}s"
            ) from exc
        except OSError as exc:
            raise AudioMixError(f"Failed to run FFmpeg: {exc}") from exc

        if proc.returncode != 0:
            tail = (proc.stderr or "").strip()[-500:]
            raise AudioMixError(f"FFmpeg audio command failed (exit {proc.returncode}): {tail}")
        return proc

    def mix(
        self,
        input_video_path: Path | str,
        output_video_path: Path | str,
        *,
        music_path: Path | str | None = None,
        sfx_manifest_path: Path | str | None = None,
        config: AudioMixConfig | None = None,
    ) -> AudioMixResult:
        """Mix optional ducked background music, run 2-pass loudnorm, and preserve video stream."""
        cfg = config or self.config
        in_video = Path(input_video_path)
        out_video = Path(output_video_path)

        if not in_video.exists() or not in_video.is_file():
            raise AudioMixError(f"Input video not found: {in_video}")

        effective_music: Path | None = None
        if music_path is not None:
            candidate = Path(music_path)
            if not candidate.exists() or not candidate.is_file():
                raise AudioMixError(f"Background music file not found: {candidate}")
            if candidate.suffix.lower() not in SUPPORTED_MUSIC_EXTENSIONS:
                raise AudioMixError(
                    f"Unsupported music format {candidate.suffix!r}; "
                    f"expected {SUPPORTED_MUSIC_EXTENSIONS}"
                )
            effective_music = candidate

        try:
            self.ffmpeg_client.check_availability()
            in_probe = self.ffmpeg_client.probe_video(in_video)
        except FFmpegError as exc:
            raise AudioMixError(f"FFmpeg preflight/probe failed: {exc}") from exc

        video_duration = float(in_probe["duration"])
        if video_duration <= 0:
            raise AudioMixError(f"Invalid input video duration: {video_duration}")

        out_video.parent.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()

        with tempfile.TemporaryDirectory(
            dir=out_video.parent,
            prefix=".staging_audio_",
        ) as tmp:
            staging_dir = Path(tmp)

            if effective_music is None and sfx_manifest_path is not None:
                try:
                    effective_music = render_soundtrack_bed(
                        sfx_manifest_path,
                        staging_dir / "sfx_bed.wav",
                        total_duration=video_duration,
                        sample_rate=cfg.audio_sample_rate,
                    )
                except SoundDesignError as exc:
                    raise AudioMixError(f"Procedural soundtrack synthesis failed: {exc}") from exc

            if effective_music is not None:
                audio_source = staging_dir / "premix.wav"
                filter_complex = build_music_duck_filter(video_duration, cfg)
                self._run_ffmpeg(
                    [
                        self.ffmpeg_client.ffmpeg_bin,
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-y",
                        "-i",
                        str(in_video),
                        "-stream_loop",
                        "-1",
                        "-i",
                        str(effective_music),
                        "-filter_complex",
                        filter_complex,
                        "-map",
                        "[aout]",
                        "-c:a",
                        "pcm_s16le",
                        str(audio_source),
                    ]
                )
            else:
                audio_source = in_video

            # Pass 1: Measure loudness statistics
            pass1 = self._run_ffmpeg(
                [
                    self.ffmpeg_client.ffmpeg_bin,
                    "-hide_banner",
                    "-y",
                    "-i",
                    str(audio_source),
                    "-vn",
                    "-af",
                    (
                        f"loudnorm=I={cfg.target_lufs}:TP={cfg.target_tp}:"
                        f"LRA={cfg.target_lra}:print_format=json"
                    ),
                    "-f",
                    "null",
                    "-",
                ]
            )
            stats = parse_loudnorm_json(pass1.stderr or "")

            # Pass 2: Linear loudness normalization + video stream copy
            staged_mp4 = staging_dir / out_video.name
            loudnorm_pass2 = (
                f"loudnorm=I={cfg.target_lufs}:TP={cfg.target_tp}:LRA={cfg.target_lra}:"
                f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
                f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
                f"offset={stats['target_offset']}:linear=true:print_format=json"
            )

            pass2_args = [
                self.ffmpeg_client.ffmpeg_bin,
                "-hide_banner",
                "-y",
                "-i",
                str(in_video),
            ]
            if effective_music is not None:
                pass2_args.extend(["-i", str(audio_source)])
                pass2_args.extend(["-map", "0:v:0", "-map", "1:a:0"])
                pass2_args.extend(["-filter:a", loudnorm_pass2])
            else:
                pass2_args.extend(["-map", "0:v:0", "-map", "0:a:0"])
                pass2_args.extend(["-af", loudnorm_pass2])

            pass2_args.extend(
                [
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-ar",
                    str(cfg.audio_sample_rate),
                    "-ac",
                    "2",
                    "-b:a",
                    cfg.audio_bitrate,
                    "-shortest",
                    "-movflags",
                    "+faststart",
                    str(staged_mp4),
                ]
            )
            pass2 = self._run_ffmpeg(pass2_args)
            pass2_stats = parse_loudnorm_json(pass2.stderr or "")

            try:
                out_probe = self.ffmpeg_client.probe_video(staged_mp4)
            except FFmpegError as exc:
                raise AudioMixError(f"Output video probe failed: {exc}") from exc

            out_duration = float(out_probe["duration"])
            drift = round(abs(out_duration - video_duration), 3)
            if drift > MAX_DURATION_DRIFT_SECONDS:
                raise AudioMixError(
                    f"Audio-video duration drift ({drift:.3f}s) exceeds {MAX_DURATION_DRIFT_SECONDS}s"
                )

            shutil.move(str(staged_mp4), str(out_video))

        elapsed = round(time.perf_counter() - start, 3)
        return AudioMixResult(
            output_path=out_video,
            duration=out_duration,
            duration_drift=drift,
            integrated_lufs=round(float(pass2_stats["output_i"]), 2),
            true_peak_dbtp=round(float(pass2_stats["output_tp"]), 2),
            music_applied=effective_music is not None,
            processing_time=elapsed,
        )


def mix_audio(
    input_video_path: Path | str,
    output_video_path: Path | str,
    *,
    music_path: Path | str | None = None,
    config: AudioMixConfig | None = None,
) -> AudioMixResult:
    """Convenience wrapper around AudioMixer.mix."""
    return AudioMixer(config=config).mix(
        input_video_path,
        output_video_path,
        music_path=music_path,
    )
