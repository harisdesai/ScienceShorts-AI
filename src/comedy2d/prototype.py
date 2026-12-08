"""Standalone 2D stick-figure comedy prototype: 'Bro Downloaded More RAM'."""

from __future__ import annotations

import json
import math
import os
import random
import tempfile
import textwrap
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame
import soundfile as sf

from src.tts.engine import KokoroTTS
from src.video.ffmpeg_client import FFmpegClient

WIDTH = 720
HEIGHT = 1280
FPS = 30
SAMPLE_RATE = 44100

# Speaker -> (Kokoro voice, speed, display color RGB)
SPEAKER_CONFIG: dict[str, tuple[str, float, tuple[int, int, int]]] = {
    "Bro": ("am_adam", 1.18, (45, 225, 255)),
    "Dude": ("am_michael", 1.12, (255, 210, 60)),
    "System": ("af_heart", 1.08, (255, 75, 110)),
}

SCRIPT_LINES: tuple[tuple[str, str, str], ...] = (
    ("Bro", "I just downloaded 64 gigs of RAM into my brain!", "smug_ram"),
    ("Dude", "Bro, that's a virus.", "deadpan"),
    ("Bro", "Nah, it's free intelligence.", "flex"),
    ("Bro", "Why am I hearing startup sounds?", "startup"),
    ("System", "Deleting unnecessary files.", "deleting"),
    ("Dude", "WAIT! THAT'S YOUR BRAIN!", "panic"),
    ("System", "Zero files found.", "zero_files"),
)

OUTLINE = (18, 20, 32)
WHITE = (248, 250, 255)


@dataclass(frozen=True)
class TimedLine:
    index: int
    speaker: str
    text: str
    beat: str
    start_sec: float
    end_sec: float
    duration_sec: float
    audio_path: Path
    rms_envelope: tuple[float, ...]


def _compute_rms_envelope(wav_path: Path, fps: int = FPS) -> tuple[float, ...]:
    with wave.open(str(wav_path), "rb") as wf:
        rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    step = max(1, int(rate / fps))
    env: list[float] = []
    for i in range(0, len(samples), step):
        chunk = samples[i : i + step]
        rms = float(np.sqrt(np.mean(chunk * chunk))) if chunk.size else 0.0
        env.append(min(1.0, rms * 4.5))
    return tuple(env)


def synthesize_dialogue_first(
    work_dir: Path,
    *,
    gap_sec: float = 0.14,
    punchline_gap_sec: float = 0.18,
    lead_in_sec: float = 0.06,
    tail_pad_sec: float = 0.35,
) -> tuple[list[TimedLine], float, float]:
    """Generate all Kokoro TTS audio first and build tight timeline from actual durations."""
    tts = KokoroTTS(device="cpu", lang_code="a")
    timeline: list[TimedLine] = []
    cursor = lead_in_sec
    max_gap = 0.0

    try:
        for idx, (speaker, text, beat) in enumerate(SCRIPT_LINES):
            voice, speed, _color = SPEAKER_CONFIG[speaker]
            wav_path = work_dir / f"line_{idx:02d}_{speaker.lower()}.wav"
            res = tts.synthesize(text, wav_path, voice=voice, speed=speed)
            dur = res.duration_seconds
            start_s = round(cursor, 3)
            end_s = round(start_s + dur, 3)
            env = _compute_rms_envelope(wav_path, fps=FPS)
            timeline.append(
                TimedLine(
                    index=idx,
                    speaker=speaker,
                    text=text,
                    beat=beat,
                    start_sec=start_s,
                    end_sec=end_s,
                    duration_sec=dur,
                    audio_path=wav_path,
                    rms_envelope=env,
                )
            )
            if idx < len(SCRIPT_LINES) - 1:
                step_gap = punchline_gap_sec if idx == len(SCRIPT_LINES) - 2 else gap_sec
                max_gap = max(max_gap, step_gap)
                cursor = end_s + step_gap
            else:
                cursor = end_s + tail_pad_sec
    finally:
        tts.release()

    return timeline, round(cursor, 3), round(max_gap, 3)


def _write_sfx(path: Path, mono: np.ndarray) -> Path:
    peak = float(np.max(np.abs(mono)))
    if peak > 0:
        mono = (mono / peak) * 0.65
    stereo = np.stack([mono, mono], axis=1).astype(np.float32)
    sf.write(str(path), stereo, SAMPLE_RATE)
    return path


def generate_sfx_cues(timeline: list[TimedLine], work_dir: Path) -> list[tuple[float, Path]]:
    """Synthesize procedural comedic SFX aligned to key story beats."""
    cues: list[tuple[float, Path]] = []

    def make_tone(dur: float, fn) -> np.ndarray:
        n = max(1, int(round(dur * SAMPLE_RATE)))
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        return fn(t)

    # 1. Sparkle ding on Bro's 64GB claim
    ding = make_tone(0.45, lambda t: (np.sin(2 * np.pi * 1046.5 * t) + 0.5 * np.sin(2 * np.pi * 1568 * t)) * np.exp(-6 * t))
    cues.append((timeline[0].start_sec + 0.2, _write_sfx(work_dir / "sfx_ding.wav", ding)))

    # 2. Deadpan low thud on "Bro, that's a virus."
    thud = make_tone(0.35, lambda t: np.sin(2 * np.pi * np.cumsum(140 * np.exp(-10 * t) + 45) / SAMPLE_RATE) * np.exp(-7 * t))
    cues.append((timeline[1].start_sec, _write_sfx(work_dir / "sfx_thud.wav", thud)))

    # 3. Ascending startup chime on "Why am I hearing startup sounds?"
    def chime_fn(t: np.ndarray) -> np.ndarray:
        freqs = np.select([t < 0.14, t < 0.28, t < 0.42], [523.25, 659.25, 783.99], default=1046.5)
        return 0.7 * np.sin(2 * np.pi * np.cumsum(freqs) / SAMPLE_RATE) * np.exp(-2.8 * t)

    cues.append((timeline[3].start_sec + 0.35, _write_sfx(work_dir / "sfx_startup.wav", make_tone(0.85, chime_fn))))

    # 4. Glitch zap on "Deleting unnecessary files."
    def glitch_fn(t: np.ndarray) -> np.ndarray:
        hz = np.where((np.floor(t * 22) % 2) == 0, 920.0, 260.0)
        return np.sign(np.sin(2 * np.pi * hz * t)) * 0.5 * np.exp(-2.2 * t)

    cues.append((timeline[4].start_sec, _write_sfx(work_dir / "sfx_glitch.wav", make_tone(0.75, glitch_fn))))

    # 5. Panic alarm + slam on "WAIT! THAT'S YOUR BRAIN!"
    def alarm_fn(t: np.ndarray) -> np.ndarray:
        hz = np.where((np.floor(t * 7) % 2) == 0, 880.0, 620.0)
        return (0.6 * np.sin(2 * np.pi * hz * t)) * np.exp(-1.8 * t)

    cues.append((timeline[5].start_sec, _write_sfx(work_dir / "sfx_alarm.wav", make_tone(0.95, alarm_fn))))

    # 6. Empty boop on "Zero files found."
    boop = make_tone(0.4, lambda t: np.sin(2 * np.pi * (330 - 180 * t) * t) * np.exp(-5.0 * t))
    cues.append((timeline[6].start_sec, _write_sfx(work_dir / "sfx_boop.wav", boop)))
    return cues


def mix_audio(
    timeline: list[TimedLine],
    sfx_cues: list[tuple[float, Path]],
    total_duration_sec: float,
    output_wav: Path,
    ffmpeg_client: FFmpegClient,
) -> None:
    """Mix dialogue WAVs and procedural SFX WAVs using FFmpeg."""
    total_inputs = len(timeline) + len(sfx_cues)
    parts: list[str] = []
    labels: list[str] = []
    cmd = [ffmpeg_client.ffmpeg_bin, "-y"]

    for idx, line in enumerate(timeline):
        cmd.extend(["-i", str(line.audio_path)])
        delay_ms = max(0, int(round(line.start_sec * 1000)))
        parts.append(
            f"[{idx}:a]aformat=sample_rates={SAMPLE_RATE}:channel_layouts=stereo,"
            f"adelay={delay_ms}|{delay_ms},volume=1.25[d{idx}]"
        )
        labels.append(f"[d{idx}]")

    offset = len(timeline)
    for idx, (start_s, sfx_path) in enumerate(sfx_cues):
        in_idx = offset + idx
        cmd.extend(["-i", str(sfx_path)])
        delay_ms = max(0, int(round(start_s * 1000)))
        parts.append(
            f"[{in_idx}:a]aformat=sample_rates={SAMPLE_RATE}:channel_layouts=stereo,"
            f"adelay={delay_ms}|{delay_ms},volume=0.38[s{idx}]"
        )
        labels.append(f"[s{idx}]")

    parts.append(
        f"{''.join(labels)}amix=inputs={total_inputs}:duration=longest:dropout_transition=0:normalize=0,"
        f"apad,atrim=0:{total_duration_sec:.3f},alimiter=limit=0.95[aout]"
    )
    cmd.extend(["-filter_complex", ";".join(parts), "-map", "[aout]", "-c:a", "pcm_s16le", str(output_wav)])
    ffmpeg_client._run(cmd, timeout=120.0)


def _draw_speed_lines(surf: pygame.Surface, cx: int, cy: int, color: tuple[int, int, int], t: float) -> None:
    for i in range(18):
        ang = (i * (2 * math.pi / 18)) + t * 2.4
        r0 = 190 + (i % 3) * 35
        r1 = 780
        p0 = (int(cx + math.cos(ang) * r0), int(cy + math.sin(ang) * r0))
        p1 = (int(cx + math.cos(ang) * r1), int(cy + math.sin(ang) * r1))
        pygame.draw.line(surf, color, p0, p1, 6 if i % 2 == 0 else 3)


def _draw_stick_character(
    surf: pygame.Surface,
    *,
    kind: str,
    x: int,
    y: int,
    scale: float,
    squash: tuple[float, float],
    expression: str,
    mouth_open: float,
    t: float,
) -> None:
    sx, sy = scale * squash[0], scale * squash[1]
    body_h = int(175 * sy)
    head_r = int(92 * sx)
    head_ry = int(92 * sy)
    head_cx = x
    head_cy = y - body_h - int(head_ry * 0.78)

    shirt_color = (40, 200, 245) if kind == "Bro" else (255, 185, 45)
    skin_color = (255, 232, 205) if kind == "Bro" else (245, 218, 185)

    # Legs
    leg_spread = int(46 * sx)
    foot_y = y + int(95 * sy)
    hip_y = y - int(25 * sy)
    pygame.draw.line(surf, OUTLINE, (x - 14, hip_y), (x - leg_spread, foot_y), max(5, int(10 * sx)))
    pygame.draw.line(surf, OUTLINE, (x + 14, hip_y), (x + leg_spread, foot_y), max(5, int(10 * sx)))

    # Torso (bold hoodie shape)
    torso_rect = pygame.Rect(x - int(36 * sx), y - body_h, int(72 * sx), int(155 * sy))
    pygame.draw.rect(surf, shirt_color, torso_rect, border_radius=max(8, int(22 * sx)))
    pygame.draw.rect(surf, OUTLINE, torso_rect, width=max(4, int(7 * sx)), border_radius=max(8, int(22 * sx)))

    # Expressive arms
    arm_y = y - body_h + int(30 * sy)
    wave = math.sin(t * 14.0) * 28.0 if expression in ("panic", "flex", "smug_ram") else math.sin(t * 4.0) * 6.0
    if expression == "panic":
        arm_l_end = (x - int(95 * sx), arm_y - int((75 + wave) * sy))
        arm_r_end = (x + int(95 * sx), arm_y - int((75 - wave) * sy))
    elif expression == "flex":
        arm_l_end = (x - int(85 * sx), arm_y - int(45 * sy))
        arm_r_end = (x + int(85 * sx), arm_y - int(45 * sy))
    else:
        arm_l_end = (x - int(72 * sx), arm_y + int((55 + wave * 0.4) * sy))
        arm_r_end = (x + int(72 * sx), arm_y + int((55 - wave * 0.4) * sy))
    pygame.draw.line(surf, OUTLINE, (x - int(30 * sx), arm_y), arm_l_end, max(5, int(10 * sx)))
    pygame.draw.line(surf, OUTLINE, (x + int(30 * sx), arm_y), arm_r_end, max(5, int(10 * sx)))
    pygame.draw.circle(surf, skin_color, arm_l_end, max(8, int(15 * sx)))
    pygame.draw.circle(surf, OUTLINE, arm_l_end, max(8, int(15 * sx)), max(3, int(5 * sx)))
    pygame.draw.circle(surf, skin_color, arm_r_end, max(8, int(15 * sx)))
    pygame.draw.circle(surf, OUTLINE, arm_r_end, max(8, int(15 * sx)), max(3, int(5 * sx)))

    # Oversized Head
    head_rect = pygame.Rect(head_cx - head_r, head_cy - head_ry, head_r * 2, head_ry * 2)
    pygame.draw.ellipse(surf, skin_color, head_rect)
    pygame.draw.ellipse(surf, OUTLINE, head_rect, max(5, int(8 * sx)))

    # Distinct accessories
    if kind == "Bro":
        # Backwards red baseball cap
        cap_rect = pygame.Rect(head_cx - int(head_r * 0.92), head_cy - int(head_ry * 1.05), int(head_r * 1.84), int(head_ry * 0.8))
        pygame.draw.arc(surf, (235, 55, 65), cap_rect, 0.0, math.pi, max(12, int(26 * sx)))
        brim = pygame.Rect(head_cx - int(head_r * 1.28), head_cy - int(head_ry * 0.52), int(head_r * 0.65), int(head_ry * 0.24))
        pygame.draw.rect(surf, (205, 35, 45), brim, border_radius=8)
        pygame.draw.rect(surf, OUTLINE, brim, width=max(3, int(5 * sx)), border_radius=8)
    else:
        # Dude's spiky hair + thick glasses
        for ox in (-36, 0, 36):
            pts = [
                (head_cx + int(ox * sx) - int(18 * sx), head_cy - int(head_ry * 0.78)),
                (head_cx + int(ox * sx), head_cy - int(head_ry * 1.25)),
                (head_cx + int(ox * sx) + int(18 * sx), head_cy - int(head_ry * 0.78)),
            ]
            pygame.draw.polygon(surf, (95, 58, 36), pts)
            pygame.draw.polygon(surf, OUTLINE, pts, max(3, int(5 * sx)))

    # Eyes
    eye_y = head_cy - int(12 * sy)
    eye_dx = int(34 * sx)
    eye_r = int((26 if expression in ("panic", "startup", "zero_files") else 21) * sx)
    for side in (-1, 1):
        ex = head_cx + side * eye_dx
        pygame.draw.circle(surf, WHITE, (ex, eye_y), eye_r)
        pygame.draw.circle(surf, OUTLINE, (ex, eye_y), eye_r, max(3, int(5 * sx)))
        if expression == "zero_files":
            # Deadpan X / blank eyes
            pygame.draw.line(surf, OUTLINE, (ex - 8, eye_y - 8), (ex + 8, eye_y + 8), 4)
            pygame.draw.line(surf, OUTLINE, (ex + 8, eye_y - 8), (ex - 8, eye_y + 8), 4)
        else:
            p_r = max(4, int((6 if expression == "panic" else 9) * sx))
            px = ex + int(math.sin(t * 16) * 4) if expression == "startup" else ex
            pygame.draw.circle(surf, OUTLINE, (px, eye_y), p_r)

    if kind == "Dude":
        # Glasses bridge & frames
        pygame.draw.line(surf, OUTLINE, (head_cx - 12, eye_y), (head_cx + 12, eye_y), max(4, int(6 * sx)))

    # Eyebrows
    brow_y = eye_y - eye_r - int(10 * sy)
    for side in (-1, 1):
        bx = head_cx + side * eye_dx
        tilt = (-12 if expression == "panic" else (8 if expression == "deadpan" else -4)) * side
        pygame.draw.line(surf, OUTLINE, (bx - 20, brow_y - tilt), (bx + 20, brow_y + tilt), max(4, int(7 * sx)))

    # Mouth (audio-reactive)
    mouth_y = head_cy + int(36 * sy)
    if mouth_open > 0.12 or expression == "panic":
        mh = int((18 + mouth_open * 34 + (22 if expression == "panic" else 0)) * sy)
        mw = int((34 + mouth_open * 16) * sx)
        mrect = pygame.Rect(head_cx - mw // 2, mouth_y - mh // 2, mw, mh)
        pygame.draw.ellipse(surf, (190, 45, 65), mrect)
        pygame.draw.ellipse(surf, OUTLINE, mrect, max(3, int(5 * sx)))
    elif expression == "smug_ram":
        pygame.draw.arc(surf, OUTLINE, (head_cx - 28, mouth_y - 16, 56, 30), math.pi, 2 * math.pi, max(4, int(6 * sx)))
    else:
        pygame.draw.line(surf, OUTLINE, (head_cx - 24, mouth_y), (head_cx + 24, mouth_y), max(4, int(6 * sx)))


def _draw_error_popup(surf: pygame.Surface, font: pygame.font.Font, x: int, y: int, title: str, msg: str) -> None:
    rect = pygame.Rect(x, y, 310, 125)
    pygame.draw.rect(surf, (238, 240, 248), rect, border_radius=10)
    pygame.draw.rect(surf, OUTLINE, rect, width=5, border_radius=10)
    bar = pygame.Rect(x, y, 310, 36)
    pygame.draw.rect(surf, (220, 45, 75), bar, border_top_left_radius=10, border_top_right_radius=10)
    pygame.draw.rect(surf, OUTLINE, bar, width=4, border_top_left_radius=10, border_top_right_radius=10)
    t_surf = font.render(title, True, WHITE)
    m_surf = font.render(msg, True, OUTLINE)
    surf.blit(t_surf, (x + 12, y + 7))
    surf.blit(m_surf, (x + 14, y + 58))


def _draw_caption(surf: pygame.Surface, font: pygame.font.Font, speaker: str, text: str) -> None:
    _v, _s, sp_color = SPEAKER_CONFIG[speaker]
    lines = textwrap.wrap(f"{speaker}: {text}", width=28)
    y_base = HEIGHT - 220 - max(0, len(lines) - 1) * 48
    for idx, line in enumerate(lines):
        y = y_base + idx * 50
        color = sp_color if idx == 0 and ":" in line else WHITE
        # Crisp thick outline
        for ox, oy in ((-3, 0), (3, 0), (0, -3), (0, 3), (-3, -3), (3, 3), (-3, 3), (3, -3)):
            out_s = font.render(line, True, OUTLINE)
            surf.blit(out_s, (WIDTH // 2 - out_s.get_width() // 2 + ox, y + oy))
        fg_s = font.render(line, True, color)
        surf.blit(fg_s, (WIDTH // 2 - fg_s.get_width() // 2, y))


def render_episode(
    *,
    output_path: Path | str = Path("outputs/testing/comedy2d/bro_ram_v1.mp4"),
) -> dict[str, Any]:
    """Synthesize dialogue + SFX, render Pygame 720x1280@30fps frames, and encode MP4."""
    t0 = time.perf_counter()
    pygame.init()
    pygame.font.init()

    cap_font = pygame.font.SysFont("arial", 38, bold=True)
    pop_font = pygame.font.SysFont("consolas", 22, bold=True)
    badge_font = pygame.font.SysFont("arial", 46, bold=True)

    resolved_out = Path(output_path).resolve()
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_client = FFmpegClient()
    ffmpeg_client.check_availability()
    encoder = ffmpeg_client.select_video_encoder()

    with tempfile.TemporaryDirectory(dir=resolved_out.parent, prefix=".comedy2d_") as tmp_dir:
        work_dir = Path(tmp_dir)

        t_tts = time.perf_counter()
        timeline, total_duration_sec, max_gap_sec = synthesize_dialogue_first(work_dir)
        tts_elapsed = round(time.perf_counter() - t_tts, 3)

        sfx_cues = generate_sfx_cues(timeline, work_dir)
        master_wav = work_dir / "master.wav"
        mix_audio(timeline, sfx_cues, total_duration_sec, master_wav, ffmpeg_client)

        total_frames = max(1, int(round(total_duration_sec * FPS)))
        canvas = pygame.Surface((WIDTH, HEIGHT))
        raw_mp4 = work_dir / "video_only.mp4"

        import subprocess

        encode_cmd = [
            ffmpeg_client.ffmpeg_bin,
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{WIDTH}x{HEIGHT}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-i",
            str(master_wav),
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
            str(resolved_out),
        ]
        proc = subprocess.Popen(encode_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None

        t_render = time.perf_counter()
        rng = random.Random(42)

        for frame_idx in range(total_frames):
            t_sec = frame_idx / float(FPS)

            # Determine active line & beat
            active_line: TimedLine | None = None
            current_beat = timeline[0].beat
            for ln in timeline:
                if ln.start_sec <= t_sec <= ln.end_sec:
                    active_line = ln
                    current_beat = ln.beat
                    break
                if t_sec > ln.end_sec:
                    current_beat = ln.beat

            mouth_val = 0.0
            if active_line is not None:
                local_f = min(
                    len(active_line.rms_envelope) - 1,
                    max(0, int((t_sec - active_line.start_sec) * FPS)),
                )
                mouth_val = active_line.rms_envelope[local_f]

            # Dynamic background & camera shake
            shake_x = shake_y = 0
            if current_beat == "smug_ram":
                canvas.fill((22, 48, 92))
                _draw_speed_lines(canvas, WIDTH // 2, 470, (45, 115, 195), t_sec)
            elif current_beat == "deadpan":
                canvas.fill((36, 42, 60))
            elif current_beat == "flex":
                canvas.fill((28, 62, 108))
            elif current_beat == "startup":
                canvas.fill((18, 84, 130))
                _draw_speed_lines(canvas, WIDTH // 2, 450, (90, 220, 255), t_sec * 1.5)
            elif current_beat == "deleting":
                canvas.fill((95, 22, 48) if (frame_idx // 3) % 2 == 0 else (58, 16, 42))
                shake_x, shake_y = rng.randint(-6, 6), rng.randint(-5, 5)
            elif current_beat == "panic":
                canvas.fill((145, 24, 34))
                _draw_speed_lines(canvas, WIDTH // 2, 460, (255, 95, 95), t_sec * 3.0)
                shake_x, shake_y = rng.randint(-14, 14), rng.randint(-12, 12)
            else:  # zero_files
                canvas.fill((24, 26, 38))

            # Ground stripe
            pygame.draw.rect(canvas, (14, 16, 26), (0, 880 + shake_y, WIDTH, 420))
            pygame.draw.line(canvas, (70, 220, 255), (0, 880 + shake_y), (WIDTH, 880 + shake_y), 5)

            # Camera framing & squash-stretch per beat
            bounce = abs(math.sin(t_sec * 10.0)) * 0.10
            if current_beat in ("smug_ram", "startup"):
                zoom = 1.32 if current_beat == "smug_ram" else 1.45 + 0.12 * math.sin(t_sec * 8.0)
                _draw_stick_character(
                    canvas,
                    kind="Bro",
                    x=WIDTH // 2 + shake_x,
                    y=890 + shake_y,
                    scale=zoom,
                    squash=(1.0 + bounce, 1.0 - bounce * 0.7),
                    expression=current_beat,
                    mouth_open=mouth_val if active_line and active_line.speaker == "Bro" else 0.0,
                    t=t_sec,
                )
                if current_beat == "smug_ram":
                    badge = badge_font.render("64 GB RAM!", True, (90, 255, 160))
                    canvas.blit(badge, (WIDTH // 2 - badge.get_width() // 2, 130 + int(math.sin(t_sec * 8) * 14)))
            elif current_beat in ("deadpan", "panic"):
                zoom = 1.34 if current_beat == "deadpan" else 1.50
                _draw_stick_character(
                    canvas,
                    kind="Dude",
                    x=WIDTH // 2 + shake_x,
                    y=890 + shake_y,
                    scale=zoom,
                    squash=(1.06, 0.94) if current_beat == "panic" else (1.0, 1.0),
                    expression=current_beat,
                    mouth_open=mouth_val if active_line and active_line.speaker == "Dude" else 0.0,
                    t=t_sec,
                )
            else:
                # Two-shot: Bro & Dude
                _draw_stick_character(
                    canvas,
                    kind="Bro",
                    x=215 + shake_x,
                    y=880 + shake_y,
                    scale=1.08,
                    squash=(1.0 + bounce * 0.6, 1.0 - bounce * 0.5),
                    expression=current_beat,
                    mouth_open=mouth_val if active_line and active_line.speaker == "Bro" else 0.0,
                    t=t_sec,
                )
                _draw_stick_character(
                    canvas,
                    kind="Dude",
                    x=505 + shake_x,
                    y=880 + shake_y,
                    scale=1.08,
                    squash=(1.0, 1.0),
                    expression="panic" if current_beat == "deleting" else "deadpan",
                    mouth_open=mouth_val if active_line and active_line.speaker == "Dude" else 0.0,
                    t=t_sec,
                )

            # Animated error popups & glitch bars
            if current_beat in ("deleting", "panic", "zero_files"):
                if current_beat == "deleting":
                    _draw_error_popup(canvas, pop_font, 55 + shake_x, 120 + int(math.sin(t_sec * 9) * 10), "SYSTEM.EXE", "DELETING BRAIN...")
                    _draw_error_popup(canvas, pop_font, 355 + shake_x, 265 - int(math.cos(t_sec * 9) * 10), "WARNING", "LOW IQ DETECTED")
                elif current_beat == "zero_files":
                    _draw_error_popup(canvas, pop_font, 205, 165, "BRAIN.SYS", "0 FILES FOUND _")
                # Glitch scanline bars
                if current_beat == "deleting":
                    for _ in range(4):
                        gy = rng.randint(60, 860)
                        pygame.draw.rect(canvas, (255, 60, 180), (0, gy, WIDTH, rng.randint(4, 12)))

            if active_line is not None:
                _draw_caption(canvas, cap_font, active_line.speaker, active_line.text)

            raw_bytes = pygame.image.tobytes(canvas, "RGB")
            proc.stdin.write(raw_bytes)

        proc.stdin.close()
        stderr_data = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg failed ({ret}): {stderr_data[-500:]}")
        render_elapsed = round(time.perf_counter() - t_render, 3)

    pygame.quit()
    total_elapsed = round(time.perf_counter() - t0, 3)
    result = {
        "title": "Bro Downloaded More RAM",
        "output_path": str(resolved_out),
        "resolution": [WIDTH, HEIGHT],
        "fps": FPS,
        "duration_seconds": total_duration_sec,
        "total_frames": total_frames,
        "max_dialogue_gap_ms": int(round(max_gap_sec * 1000)),
        "tts_time_seconds": tts_elapsed,
        "render_encode_time_seconds": render_elapsed,
        "total_production_time_seconds": total_elapsed,
        "dialogue_timeline": [
            {"speaker": l.speaker, "start_sec": l.start_sec, "end_sec": l.end_sec, "duration_sec": l.duration_sec}
            for l in timeline
        ],
    }
    meta_path = resolved_out.with_name(f"{resolved_out.stem}_metadata.json")
    meta_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(f"COMEDY2D_RESULT={json.dumps(render_episode())}")
