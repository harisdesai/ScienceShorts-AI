"""Voice, procedural SFX, audio mixing, and caption synchronization for Glitchverse."""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
import time
import wave
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from src.entertainment.episode_schema import (
    ALLOWED_CHARACTERS,
    CharacterAction,
    DialogueLine,
    Episode,
    Scene,
    validate_episode,
)
from src.subtitles.caption_generator import escape_ass_text, format_ass_timestamp
from src.subtitles.caption_style import CaptionStyle, build_ass_header, resolve_font_name
from src.tts.engine import KokoroTTS, TTSResult
from src.video.ffmpeg_client import FFmpegClient
from src.video.transitions import escape_ffmpeg_filter_path


class VoiceDirectorError(RuntimeError):
    """Raised when voice synthesis, timing validation, SFX, or mixing fails."""


@dataclass(frozen=True)
class VoiceProfile:
    """Character-specific Kokoro voice and speaking speed configuration."""

    character: str
    voice: str
    speed: float
    lang_code: str = "a"


VOICE_PROFILES: dict[str, VoiceProfile] = {
    "Fridge.exe": VoiceProfile(character="Fridge.exe", voice="am_adam", speed=1.08),
    "Laggy": VoiceProfile(character="Laggy", voice="am_michael", speed=0.85),
    "Error404": VoiceProfile(character="Error404", voice="af_heart", speed=1.02),
    "Intern": VoiceProfile(character="Intern", voice="af_bella", speed=1.14),
}

SFX_SAMPLE_RATE = 44100
SUPPORTED_COMEDIC_SFX: tuple[str, ...] = (
    "gravity_off",
    "gravity_panel_activate",
    "gravity_restore",
    "gravity_500",
    "screen_glitch",
    "warning_flash",
    "warning_bob",
    "lighting_alert",
)


@dataclass(frozen=True)
class DialogueTrack:
    """Synthesized dialogue clip bound to its timeline window."""

    scene_id: str
    speaker: str
    text: str
    voice: str
    speed: float
    start_sec: float
    allocated_end_sec: float
    actual_duration_sec: float
    audio_path: Path
    cached: bool


@dataclass(frozen=True)
class SfxCue:
    """Procedural comedic SFX clip bound to an environment effect timestamp."""

    effect: str
    start_sec: float
    duration_sec: float
    audio_path: Path


def get_voice_profile(character: str) -> VoiceProfile:
    """Return the configured VoiceProfile for a supported Glitchverse character."""
    if character not in ALLOWED_CHARACTERS or character not in VOICE_PROFILES:
        raise VoiceDirectorError(f"Unsupported character for voice assignment: {character!r}")
    return VOICE_PROFILES[character]


def _measure_wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
    if rate <= 0:
        raise VoiceDirectorError(f"Invalid WAV sample rate in {path}")
    return round(frames / float(rate), 3)


def _dialogue_cache_path(
    cache_dir: Path,
    profile: VoiceProfile,
    text: str,
) -> Path:
    digest = hashlib.sha256(
        f"{profile.character}|{profile.voice}|{profile.speed:.3f}|{text.strip()}".encode("utf-8")
    ).hexdigest()[:16]
    safe_name = profile.character.lower().replace(".", "_")
    return cache_dir / f"{safe_name}_{profile.voice}_{digest}.wav"


def validate_dialogue_fit(
    line: DialogueLine,
    actual_duration_sec: float,
    *,
    tolerance_sec: float = 0.20,
) -> None:
    """Ensure synthesized speech fits its allocated dialogue window without silent truncation."""
    allocated = line.end_sec - line.start_sec
    if actual_duration_sec <= 0:
        raise VoiceDirectorError(f"Synthesized audio for {line.speaker} has zero duration.")
    if actual_duration_sec > allocated + tolerance_sec:
        raise VoiceDirectorError(
            f"Dialogue for {line.speaker} ({actual_duration_sec:.2f}s) exceeds allocated slot "
            f"({allocated:.2f}s + {tolerance_sec:.2f}s tolerance): {line.text!r}"
        )


def synthesize_episode_dialogue(
    episode: Episode,
    *,
    cache_dir: Path | str = Path("outputs/cache/glitchverse/tts"),
    tts_engine: KokoroTTS | None = None,
    tolerance_sec: float = 0.25,
) -> list[DialogueTrack]:
    """Synthesize (or load cached) Kokoro TTS dialogue tracks and validate timing fit."""
    resolved_cache = Path(cache_dir).resolve()
    resolved_cache.mkdir(parents=True, exist_ok=True)

    owns_engine = tts_engine is None
    engine = tts_engine or KokoroTTS(device="cpu", lang_code="a")
    tracks: list[DialogueTrack] = []

    try:
        for scene in episode.scenes:
            for line in scene.dialogue:
                profile = get_voice_profile(line.speaker)
                wav_path = _dialogue_cache_path(resolved_cache, profile, line.text)
                if wav_path.exists() and wav_path.stat().st_size > 44:
                    duration = _measure_wav_duration(wav_path)
                    cached = True
                else:
                    result: TTSResult = engine.synthesize(
                        line.text,
                        wav_path,
                        voice=profile.voice,
                        speed=profile.speed,
                    )
                    duration = result.duration_seconds
                    cached = False

                validate_dialogue_fit(line, duration, tolerance_sec=tolerance_sec)
                tracks.append(
                    DialogueTrack(
                        scene_id=scene.scene_id,
                        speaker=line.speaker,
                        text=line.text,
                        voice=profile.voice,
                        speed=profile.speed,
                        start_sec=line.start_sec,
                        allocated_end_sec=line.end_sec,
                        actual_duration_sec=duration,
                        audio_path=wav_path,
                        cached=cached,
                    )
                )
    finally:
        if owns_engine:
            engine.release()

    return tracks


def synchronize_episode_with_audio(
    episode: Episode,
    tracks: list[DialogueTrack],
) -> Episode:
    """Align 'talk' animations and dialogue end times to actual synthesized audio durations."""
    track_by_key: dict[tuple[str, str, float], DialogueTrack] = {
        (t.scene_id, t.speaker, round(t.start_sec, 3)): t for t in tracks
    }

    updated_scenes: list[Scene] = []
    for scene in episode.scenes:
        new_dialogue: list[DialogueLine] = []
        speaker_windows: dict[str, tuple[float, float]] = {}

        for line in scene.dialogue:
            tr = track_by_key.get((scene.scene_id, line.speaker, round(line.start_sec, 3)))
            if tr is None:
                new_dialogue.append(line)
                continue
            synced_end = min(scene.end_sec, round(line.start_sec + tr.actual_duration_sec, 3))
            if synced_end <= line.start_sec + 0.6:
                synced_end = min(scene.end_sec, line.end_sec)
            new_dialogue.append(replace(line, end_sec=synced_end))
            speaker_windows[line.speaker] = (line.start_sec, synced_end)

        new_actions: list[CharacterAction] = []
        for act in scene.actions:
            if act.action == "talk" and act.character in speaker_windows:
                w_start, w_end = speaker_windows[act.character]
                # Keep non-overlapping guarantee with any subsequent action for the same character
                next_starts = [
                    other.start_sec
                    for other in scene.actions
                    if other.character == act.character and other.start_sec >= act.end_sec - 1e-3 and other is not act
                ]
                capped_end = min(w_end, min(next_starts)) if next_starts else w_end
                if capped_end > w_start + 0.05:
                    new_actions.append(replace(act, start_sec=w_start, end_sec=capped_end))
                    continue
            new_actions.append(act)

        updated_scenes.append(
            replace(
                scene,
                dialogue=tuple(new_dialogue),
                actions=tuple(new_actions),
            )
        )

    return replace(episode, scenes=tuple(updated_scenes))


def synthesize_comedic_sfx(
    effect: str,
    output_path: Path | str,
    *,
    duration: float | None = None,
    sample_rate: int = SFX_SAMPLE_RATE,
) -> SfxCue:
    """Synthesize procedural comedic stereo SFX for Glitchverse environment effects."""
    if effect not in SUPPORTED_COMEDIC_SFX:
        raise VoiceDirectorError(f"Unsupported comedic SFX effect: {effect!r}")

    out_path = Path(output_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    default_durations = {
        "gravity_off": 1.4,
        "gravity_panel_activate": 0.7,
        "gravity_restore": 1.1,
        "gravity_500": 1.2,
        "screen_glitch": 0.9,
        "warning_flash": 0.9,
        "warning_bob": 0.6,
        "lighting_alert": 0.8,
    }
    dur = float(duration if duration is not None else default_durations[effect])
    n = max(1, int(round(dur * sample_rate)))
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)

    if effect == "gravity_off":
        # Descending cartoon power-down + spring boing
        freq = 680.0 * np.exp(-2.6 * t) + 90.0
        phase = 2.0 * np.pi * np.cumsum(freq) / sample_rate
        boing = 0.35 * np.sin(2.0 * np.pi * (240.0 + 90.0 * np.sin(2.0 * np.pi * 12.0 * t)) * t)
        mono = (0.55 * np.sin(phase) + boing) * np.exp(-1.5 * t)
    elif effect in ("gravity_panel_activate", "warning_bob"):
        # Upward bubbly sci-fi shimmer
        freq = 320.0 + 420.0 * (t / max(dur, 0.01)) + 45.0 * np.sin(2.0 * np.pi * 16.0 * t)
        phase = 2.0 * np.pi * np.cumsum(freq) / sample_rate
        mono = 0.50 * np.sin(phase) * np.sin(np.pi * t / max(dur, 0.01))
    elif effect in ("gravity_restore", "gravity_500"):
        # Heavy thud + rubbery bounce (extra sub-bass punch for gravity_500)
        thud_freq = (180.0 if effect == "gravity_500" else 150.0) * np.exp(-9.0 * t) + 38.0
        thud_phase = 2.0 * np.pi * np.cumsum(thud_freq) / sample_rate
        thud = 0.85 * np.sin(thud_phase) * np.exp(-4.5 * t)
        bounce = 0.35 * np.sin(2.0 * np.pi * 190.0 * t) * np.exp(-3.2 * np.maximum(0.0, t - 0.12))
        mono = thud + bounce
    elif effect == "screen_glitch":
        # Stuttering digital glitch chirps
        rng = np.random.default_rng(404)
        step_hz = np.where((np.floor(t * 18.0) % 2) == 0, 880.0, 310.0)
        sq = np.sign(np.sin(2.0 * np.pi * step_hz * t))
        gate = (np.floor(t * 24.0) % 3) != 0
        noise = rng.uniform(-0.25, 0.25, n).astype(np.float32)
        mono = (0.35 * sq + noise) * gate * np.exp(-1.2 * t)
    else:
        # Warning alert / lighting alert: two-tone comedic beep-boop
        tone_hz = np.where((np.floor(t * 5.0) % 2) == 0, 920.0, 620.0)
        mono = 0.45 * np.sin(2.0 * np.pi * tone_hz * t) * np.sin(np.pi * t / max(dur, 0.01))

    peak = float(np.max(np.abs(mono)))
    if peak > 0:
        mono = (mono / peak) * 0.65
    stereo = np.stack([mono, mono], axis=1).astype(np.float32)
    sf.write(str(out_path), stereo, sample_rate)
    return SfxCue(effect=effect, start_sec=0.0, duration_sec=round(dur, 3), audio_path=out_path)


def generate_episode_sfx(
    episode: Episode,
    *,
    sfx_dir: Path | str = Path("outputs/cache/glitchverse/sfx"),
) -> list[SfxCue]:
    """Generate procedural comedic SFX cues for all environment effects in an episode."""
    resolved_dir = Path(sfx_dir).resolve()
    resolved_dir.mkdir(parents=True, exist_ok=True)
    cues: list[SfxCue] = []
    for s_idx, scene in enumerate(episode.scenes):
        for e_idx, eff in enumerate(scene.environment_effects):
            if eff.effect not in SUPPORTED_COMEDIC_SFX:
                continue
            wav_path = resolved_dir / f"{scene.scene_id}_{e_idx}_{eff.effect}.wav"
            cue = synthesize_comedic_sfx(eff.effect, wav_path)
            cues.append(replace(cue, start_sec=eff.start_sec))
    return cues


def build_audio_mix_filter(
    dialogue_tracks: list[DialogueTrack],
    sfx_cues: list[SfxCue],
    *,
    total_duration_sec: float,
    sample_rate: int = SFX_SAMPLE_RATE,
    sfx_volume: float = 0.42,
) -> str:
    """Build an FFmpeg filter_complex string mixing delayed dialogue and SFX tracks."""
    total_inputs = len(dialogue_tracks) + len(sfx_cues)
    if total_inputs == 0:
        raise VoiceDirectorError("No dialogue or SFX tracks provided to mix.")

    parts: list[str] = []
    labels: list[str] = []

    for idx, tr in enumerate(dialogue_tracks):
        delay_ms = max(0, int(round(tr.start_sec * 1000)))
        lbl = f"dlg{idx}"
        parts.append(
            f"[{idx}:a]aformat=sample_rates={sample_rate}:channel_layouts=stereo,"
            f"adelay={delay_ms}|{delay_ms},volume=1.15[{lbl}]"
        )
        labels.append(f"[{lbl}]")

    offset = len(dialogue_tracks)
    for idx, cue in enumerate(sfx_cues):
        in_idx = offset + idx
        delay_ms = max(0, int(round(cue.start_sec * 1000)))
        lbl = f"sfx{idx}"
        parts.append(
            f"[{in_idx}:a]aformat=sample_rates={sample_rate}:channel_layouts=stereo,"
            f"adelay={delay_ms}|{delay_ms},volume={sfx_volume:.2f}[{lbl}]"
        )
        labels.append(f"[{lbl}]")

    joined = "".join(labels)
    parts.append(
        f"{joined}amix=inputs={total_inputs}:duration=longest:dropout_transition=0:normalize=0,"
        f"apad,atrim=0:{total_duration_sec:.3f},alimiter=limit=0.95[aout]"
    )
    return ";".join(parts)


def mix_episode_audio(
    dialogue_tracks: list[DialogueTrack],
    sfx_cues: list[SfxCue],
    output_wav: Path | str,
    *,
    total_duration_sec: float,
    ffmpeg_client: FFmpegClient | None = None,
) -> Path:
    """Mix dialogue WAVs and procedural SFX WAVs into a single master WAV via FFmpeg."""
    client = ffmpeg_client or FFmpegClient()
    client.check_availability()

    out_path = Path(output_wav).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    filter_complex = build_audio_mix_filter(
        dialogue_tracks,
        sfx_cues,
        total_duration_sec=total_duration_sec,
    )

    cmd = [client.ffmpeg_bin, "-y"]
    for tr in dialogue_tracks:
        cmd.extend(["-i", str(tr.audio_path)])
    for cue in sfx_cues:
        cmd.extend(["-i", str(cue.audio_path)])
    cmd.extend(
        [
            "-filter_complex",
            filter_complex,
            "-map",
            "[aout]",
            "-c:a",
            "pcm_s16le",
            "-ar",
            str(SFX_SAMPLE_RATE),
            str(out_path),
        ]
    )
    client._run(cmd, timeout=120.0)
    return out_path


def generate_episode_captions(
    tracks: list[DialogueTrack],
    output_ass: Path | str,
    *,
    resolution: tuple[int, int] = (540, 960),
) -> Path:
    """Generate readable ASS subtitles synchronized with actual dialogue durations."""
    res_x, res_y = resolution
    scale_factor = res_y / 1920.0
    margin_lr = max(24, int(round(48 * scale_factor)))
    style = CaptionStyle(
        play_res_x=res_x,
        play_res_y=res_y,
        font_name=resolve_font_name(),
        font_size=max(30, int(round(68 * scale_factor))),
        outline=max(3, int(round(6 * scale_factor))),
        shadow=max(1, int(round(3 * scale_factor))),
        margin_v=max(90, int(round(200 * scale_factor))),
        margin_l=margin_lr,
        margin_r=margin_lr,
        uppercase=False,
    )
    import textwrap

    header = build_ass_header(style)
    events: list[str] = []
    for tr in tracks:
        start_ts = format_ass_timestamp(tr.start_sec)
        end_ts = format_ass_timestamp(tr.start_sec + tr.actual_duration_sec)
        speaker_tag = escape_ass_text(tr.speaker)
        wrapped = "\\N".join(textwrap.wrap(escape_ass_text(tr.text), width=26) or [""])
        line = f"{{\\c&H00FFF0&}}{speaker_tag}:{{\\c&H00FFFFFF&}} {wrapped}"
        events.append(f"Dialogue: 0,{start_ts},{end_ts},Default,,0,0,0,,{line}")

    out_path = Path(output_ass).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(header + "\n" + "\n".join(events) + "\n", encoding="utf-8")
    return out_path


def mux_audiovisual_episode(
    video_path: Path | str,
    audio_path: Path | str,
    ass_path: Path | str,
    output_path: Path | str,
    *,
    ffmpeg_client: FFmpegClient | None = None,
) -> dict[str, Any]:
    """Burn ASS captions and mux master audio onto rendered video via FFmpeg."""
    client = ffmpeg_client or FFmpegClient()
    client.check_availability()
    encoder = client.select_video_encoder()

    vid = Path(video_path).resolve()
    aud = Path(audio_path).resolve()
    ass = Path(ass_path).resolve()
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    escaped_ass = escape_ffmpeg_filter_path(ass)
    cmd = [
        client.ffmpeg_bin,
        "-y",
        "-i",
        str(vid),
        "-i",
        str(aud),
        "-vf",
        f"ass='{escaped_ass}'",
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        encoder,
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        "-shortest",
        str(out),
    ]
    t0 = time.perf_counter()
    client._run(cmd, timeout=180.0)
    return {
        "output_path": str(out),
        "video_encoder": encoder,
        "mux_time_seconds": round(time.perf_counter() - t0, 3),
    }


def produce_audiovisual_episode(
    episode_source: Episode | dict[str, Any] | Path | str,
    *,
    output_path: Path | str = Path("outputs/testing/glitchverse/gravity_episode_v1.mp4"),
    fps: int = 24,
    resolution: tuple[int, int] = (540, 960),
    samples: int = 16,
    cache_dir: Path | str = Path("outputs/cache/glitchverse/tts"),
    sfx_dir: Path | str = Path("outputs/cache/glitchverse/sfx"),
    blender_bin: str = r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe",
) -> dict[str, Any]:
    """Full Glitchverse audiovisual production: TTS + SFX + sync talk + EEVEE + captions + FFmpeg mux."""
    import subprocess
    import sys
    from src.entertainment.blender import episode_renderer
    from src.entertainment.episode_schema import episode_to_dict

    t_total = time.perf_counter()
    episode = episode_renderer.load_and_validate_episode(episode_source)

    t_tts = time.perf_counter()
    tracks = synthesize_episode_dialogue(episode, cache_dir=cache_dir)
    tts_elapsed = round(time.perf_counter() - t_tts, 3)

    synced_episode = synchronize_episode_with_audio(episode, tracks)
    sfx_cues = generate_episode_sfx(synced_episode, sfx_dir=sfx_dir)

    resolved_out = Path(output_path).resolve()
    resolved_out.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=resolved_out.parent, prefix=".av_prod_") as tmp_dir:
        work_dir = Path(tmp_dir)
        silent_mp4 = work_dir / "silent_video.mp4"
        master_wav = work_dir / "master_audio.wav"
        captions_ass = work_dir / "captions.ass"

        mix_episode_audio(
            tracks,
            sfx_cues,
            master_wav,
            total_duration_sec=synced_episode.total_duration_sec,
        )
        generate_episode_captions(tracks, captions_ass, resolution=resolution)

        if episode_renderer.bpy is not None:
            render_meta = episode_renderer.render_episode(
                synced_episode,
                output_path=silent_mp4,
                fps=fps,
                resolution=resolution,
                samples=samples,
            )
        else:
            synced_json = work_dir / "synced_episode.json"
            synced_json.write_text(json.dumps(episode_to_dict(synced_episode)), encoding="utf-8")
            project_root = Path(__file__).resolve().parents[2]
            expr = (
                f"import sys; sys.path.insert(0, {str(project_root)!r}); "
                "from src.entertainment.blender.episode_renderer import render_episode; "
                f"render_episode({str(synced_json)!r}, output_path={str(silent_mp4)!r}, "
                f"fps={int(fps)}, resolution={tuple(resolution)!r}, samples={int(samples)})"
            )
            proc = subprocess.run(
                [blender_bin, "-b", "--python-expr", expr],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0 or not silent_mp4.exists():
                tail = (proc.stderr or proc.stdout or "")[-600:]
                raise VoiceDirectorError(f"Blender render failed (exit {proc.returncode}): {tail}")
            meta_file = silent_mp4.with_name(f"{silent_mp4.stem}_metadata.json")
            render_meta = json.loads(meta_file.read_text(encoding="utf-8"))

        mux_meta = mux_audiovisual_episode(silent_mp4, master_wav, captions_ass, resolved_out)

    total_elapsed = round(time.perf_counter() - t_total, 3)
    metadata = {
        "title": synced_episode.title,
        "output_path": str(resolved_out),
        "duration_seconds": synced_episode.total_duration_sec,
        "fps": fps,
        "resolution": list(resolution),
        "samples": samples,
        "voice_assignments": {k: asdict(v) for k, v in VOICE_PROFILES.items()},
        "dialogue_tracks": [
            {
                "speaker": t.speaker,
                "voice": t.voice,
                "speed": t.speed,
                "start_sec": t.start_sec,
                "actual_duration_sec": t.actual_duration_sec,
                "cached": t.cached,
            }
            for t in tracks
        ],
        "sfx_count": len(sfx_cues),
        "tts_time_seconds": tts_elapsed,
        "render_time_seconds": render_meta["render_time_seconds"],
        "mux_time_seconds": mux_meta["mux_time_seconds"],
        "total_production_time_seconds": total_elapsed,
    }
    meta_path = resolved_out.with_name(f"{resolved_out.stem}_metadata.json")
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    metadata["metadata_path"] = str(meta_path)
    return metadata


if __name__ == "__main__":
    from src.entertainment.story_director import get_gravity_episode_fixture

    print(f"AV_EPISODE_RESULT={json.dumps(produce_audiovisual_episode(get_gravity_episode_fixture()))}")
