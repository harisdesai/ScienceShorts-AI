"""Bro Logic V2: polished 1080x1920 2D internet comedy animation using Pygame, Kokoro, and FFmpeg."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import subprocess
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

WIDTH = 1080
HEIGHT = 1920
FPS = 30
SAMPLE_RATE = 44100

SPEAKER_CONFIG: dict[str, tuple[str, float, tuple[int, int, int]]] = {
    "Bro": ("am_adam", 1.18, (45, 230, 255)),
    "Dude": ("am_michael", 1.12, (255, 210, 60)),
    "System": ("af_heart", 1.08, (255, 70, 120)),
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

EMPHASIS_WORDS = frozenset(
    {"64", "GIGS", "RAM", "BRAIN", "BRAIN!", "VIRUS.", "FREE", "INTELLIGENCE.", "STARTUP", "DELETING", "WAIT!", "YOUR", "ZERO", "FILES", "FOUND."}
)

OUTLINE = (16, 18, 28)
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


def _measure_wav_duration(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as wf:
        return round(wf.getnframes() / float(wf.getframerate()), 3)


def _cache_wav_path(cache_dir: Path, speaker: str, voice: str, speed: float, text: str) -> Path:
    digest = hashlib.sha256(f"{speaker}|{voice}|{speed:.3f}|{text}".encode("utf-8")).hexdigest()[:14]
    return cache_dir / f"{speaker.lower()}_{voice}_{digest}.wav"


def synthesize_dialogue_first(
    cache_dir: Path,
    *,
    gap_sec: float = 0.14,
    punchline_gap_sec: float = 0.18,
    lead_in_sec: float = 0.06,
    tail_pad_sec: float = 0.45,
) -> tuple[list[TimedLine], float, float]:
    """Generate or reuse cached Kokoro TTS audio first and build tight audio-driven timeline."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    tts: KokoroTTS | None = None
    timeline: list[TimedLine] = []
    cursor = lead_in_sec
    max_gap = 0.0

    try:
        for idx, (speaker, text, beat) in enumerate(SCRIPT_LINES):
            voice, speed, _color = SPEAKER_CONFIG[speaker]
            wav_path = _cache_wav_path(cache_dir, speaker, voice, speed, text)
            if wav_path.exists() and wav_path.stat().st_size > 44:
                dur = _measure_wav_duration(wav_path)
            else:
                if tts is None:
                    tts = KokoroTTS(device="cpu", lang_code="a")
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
        if tts is not None:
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
    """Synthesize procedural comedic SFX aligned to beats."""
    cues: list[tuple[float, Path]] = []

    def make_tone(dur: float, fn) -> np.ndarray:
        n = max(1, int(round(dur * SAMPLE_RATE)))
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        return fn(t)

    ding = make_tone(0.45, lambda t: (np.sin(2 * np.pi * 1046.5 * t) + 0.5 * np.sin(2 * np.pi * 1568 * t)) * np.exp(-6 * t))
    cues.append((timeline[0].start_sec + 0.15, _write_sfx(work_dir / "sfx_ding.wav", ding)))

    thud = make_tone(0.35, lambda t: np.sin(2 * np.pi * np.cumsum(140 * np.exp(-10 * t) + 45) / SAMPLE_RATE) * np.exp(-7 * t))
    cues.append((timeline[1].start_sec, _write_sfx(work_dir / "sfx_thud.wav", thud)))

    def chime_fn(t: np.ndarray) -> np.ndarray:
        freqs = np.select([t < 0.14, t < 0.28, t < 0.42], [523.25, 659.25, 783.99], default=1046.5)
        return 0.7 * np.sin(2 * np.pi * np.cumsum(freqs) / SAMPLE_RATE) * np.exp(-2.8 * t)

    cues.append((timeline[3].start_sec + 0.35, _write_sfx(work_dir / "sfx_startup.wav", make_tone(0.85, chime_fn))))

    def glitch_fn(t: np.ndarray) -> np.ndarray:
        hz = np.where((np.floor(t * 22) % 2) == 0, 920.0, 260.0)
        return np.sign(np.sin(2 * np.pi * hz * t)) * 0.5 * np.exp(-2.2 * t)

    cues.append((timeline[4].start_sec, _write_sfx(work_dir / "sfx_glitch.wav", make_tone(0.75, glitch_fn))))

    def alarm_fn(t: np.ndarray) -> np.ndarray:
        hz = np.where((np.floor(t * 7) % 2) == 0, 880.0, 620.0)
        return (0.65 * np.sin(2 * np.pi * hz * t)) * np.exp(-1.7 * t)

    cues.append((timeline[5].start_sec, _write_sfx(work_dir / "sfx_alarm.wav", make_tone(0.95, alarm_fn))))

    boop = make_tone(0.45, lambda t: np.sin(2 * np.pi * (330 - 180 * t) * t) * np.exp(-4.5 * t))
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
    for i in range(22):
        ang = (i * (2 * math.pi / 22)) + t * 2.8
        r0 = 250 + (i % 3) * 45
        r1 = 1150
        p0 = (int(cx + math.cos(ang) * r0), int(cy + math.sin(ang) * r0))
        p1 = (int(cx + math.cos(ang) * r1), int(cy + math.sin(ang) * r1))
        pygame.draw.line(surf, color, p0, p1, 8 if i % 2 == 0 else 4)


def _draw_download_computer(
    surf: pygame.Surface,
    font_title: pygame.font.Font,
    font_sub: pygame.font.Font,
    *,
    x: int,
    y: int,
    w: int,
    h: int,
    progress: float,
    mode: str,
    t: float,
) -> None:
    """Draw animated computer monitor showing Bro downloading RAM or brain deletion."""
    # Monitor stand
    pygame.draw.rect(surf, (42, 50, 74), (x + w // 2 - 28, y + h, 56, 52))
    pygame.draw.rect(surf, OUTLINE, (x + w // 2 - 28, y + h, 56, 52), 5)
    pygame.draw.rect(surf, (65, 78, 110), (x + w // 2 - 90, y + h + 46, 180, 22), border_radius=8)
    pygame.draw.rect(surf, OUTLINE, (x + w // 2 - 90, y + h + 46, 180, 22), 5, border_radius=8)

    # Monitor outer bezel
    bezel = pygame.Rect(x, y, w, h)
    pygame.draw.rect(surf, (38, 45, 68), bezel, border_radius=22)
    pygame.draw.rect(surf, OUTLINE, bezel, 8, border_radius=22)

    # Inner screen
    scr = pygame.Rect(x + 20, y + 20, w - 40, h - 40)
    bg_col = (14, 34, 64) if mode != "deleting" else (56, 14, 36)
    pygame.draw.rect(surf, bg_col, scr, border_radius=12)
    pygame.draw.rect(surf, (80, 230, 255) if mode != "deleting" else (255, 70, 110), scr, 4, border_radius=12)

    # Browser header bar
    bar = pygame.Rect(scr.x + 12, scr.y + 12, scr.w - 24, 42)
    hdr_col = (35, 130, 210) if mode != "deleting" else (210, 40, 75)
    pygame.draw.rect(surf, hdr_col, bar, border_radius=8)
    title_txt = "FREE-RAM-4-BRAIN.EXE" if mode != "deleting" else "BRAIN_CLEANER.EXE"
    surf.blit(font_sub.render(title_txt, True, WHITE), (bar.x + 14, bar.y + 8))

    # Main status text + animated progress bar
    status_txt = "64 GB RAM DOWNLOADED!" if (mode == "done" or progress >= 0.99) else ("DELETING BRAIN..." if mode == "deleting" else f"DOWNLOADING RAM... {int(progress * 100)}%")
    st_surf = font_title.render(status_txt, True, (90, 255, 165) if mode != "deleting" else (255, 95, 120))
    surf.blit(st_surf, (scr.centerx - st_surf.get_width() // 2, scr.y + 82))

    p_rect = pygame.Rect(scr.x + 36, scr.y + 142, scr.w - 72, 46)
    pygame.draw.rect(surf, (22, 26, 42), p_rect, border_radius=12)
    fill_w = max(12, int((p_rect.w - 8) * min(1.0, max(0.05, progress))))
    fill_col = (70, 255, 150) if mode != "deleting" else (255, 70, 100)
    pygame.draw.rect(surf, fill_col, (p_rect.x + 4, p_rect.y + 4, fill_w, p_rect.h - 8), border_radius=9)
    pygame.draw.rect(surf, WHITE, p_rect, 4, border_radius=12)

    # Pulsing CTA button
    btn_scale = 1.0 + 0.05 * math.sin(t * 10.0)
    bw, bh = int(260 * btn_scale), int(48 * btn_scale)
    btn = pygame.Rect(scr.centerx - bw // 2, scr.y + 206, bw, bh)
    pygame.draw.rect(surf, (255, 195, 40) if mode != "deleting" else (255, 50, 80), btn, border_radius=12)
    pygame.draw.rect(surf, OUTLINE, btn, 4, border_radius=12)
    b_txt = "100% LEGIT!" if mode != "deleting" else "UNINSTALLING..."
    bt = font_sub.render(b_txt, True, OUTLINE if mode != "deleting" else WHITE)
    surf.blit(bt, (btn.centerx - bt.get_width() // 2, btn.centery - bt.get_height() // 2))


def _draw_character(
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
    font_badge: pygame.font.Font,
) -> None:
    sx, sy = scale * squash[0], scale * squash[1]
    body_h = int(235 * sy)
    head_r = int(128 * sx)
    head_ry = int(124 * sy)
    head_cx = x
    head_cy = y - body_h - int(head_ry * 0.76)

    shirt_color = (35, 205, 250) if kind == "Bro" else (255, 175, 40)
    shirt_shadow = (22, 160, 205) if kind == "Bro" else (215, 135, 25)
    skin_color = (255, 232, 204) if kind == "Bro" else (246, 218, 184)

    # Legs with shoes
    leg_spread = int(58 * sx)
    hip_y = y - int(26 * sy)
    foot_y = y + int(130 * sy)
    lw = max(7, int(13 * sx))
    for side in (-1, 1):
        fx = x + side * leg_spread
        pygame.draw.line(surf, OUTLINE, (x + side * 18, hip_y), (fx, foot_y), lw)
        shoe = pygame.Rect(fx - int(24 * sx), foot_y - int(10 * sy), int(48 * sx), int(24 * sy))
        pygame.draw.rect(surf, (220, 50, 65) if kind == "Bro" else (65, 75, 95), shoe, border_radius=10)
        pygame.draw.rect(surf, OUTLINE, shoe, 5, border_radius=10)

    # Hoodie torso + shading
    torso = pygame.Rect(x - int(54 * sx), y - body_h, int(108 * sx), int(215 * sy))
    pygame.draw.rect(surf, shirt_color, torso, border_radius=max(12, int(30 * sx)))
    pygame.draw.rect(surf, shirt_shadow, (torso.x, torso.y + torso.h // 2, torso.w, torso.h // 2), border_bottom_left_radius=30, border_bottom_right_radius=30)
    pygame.draw.rect(surf, OUTLINE, torso, max(6, int(9 * sx)), border_radius=max(12, int(30 * sx)))

    if kind == "Bro":
        # Hoodie drawstrings
        pygame.draw.line(surf, WHITE, (x - 12, y - body_h + 12), (x - 14, y - body_h + 62), 5)
        pygame.draw.line(surf, WHITE, (x + 12, y - body_h + 12), (x + 14, y - body_h + 62), 5)

    # Expressive arms + hands
    arm_y = y - body_h + int(42 * sy)
    wave = math.sin(t * 15.0) * 38.0 if expression in ("panic", "flex", "smug_ram") else math.sin(t * 4.0) * 8.0
    if expression == "panic":
        arm_l = (x - int(135 * sx), arm_y - int((95 + wave) * sy))
        arm_r = (x + int(135 * sx), arm_y - int((95 - wave) * sy))
    elif expression == "flex":
        arm_l = (x - int(125 * sx), arm_y - int(55 * sy))
        arm_r = (x + int(125 * sx), arm_y - int(55 * sy))
    elif expression == "smug_ram":
        arm_l = (x - int(115 * sx), arm_y + int(35 * sy))
        arm_r = (x + int(130 * sx), arm_y - int((75 + wave * 0.4) * sy))
    else:
        arm_l = (x - int(96 * sx), arm_y + int((72 + wave * 0.4) * sy))
        arm_r = (x + int(96 * sx), arm_y + int((72 - wave * 0.4) * sy))

    for ax_sign, end_pt in ((-1, arm_l), (1, arm_r)):
        pygame.draw.line(surf, OUTLINE, (x + ax_sign * int(44 * sx), arm_y), end_pt, lw)
        hr = max(12, int(22 * sx))
        pygame.draw.circle(surf, skin_color, end_pt, hr)
        pygame.draw.circle(surf, OUTLINE, end_pt, hr, max(4, int(6 * sx)))

    # Head (or hollow wireframe punchline skull for Bro on zero_files!)
    head_rect = pygame.Rect(head_cx - head_r, head_cy - head_ry, head_r * 2, head_ry * 2)
    if kind == "Bro" and expression == "zero_files":
        pygame.draw.ellipse(surf, (22, 32, 52), head_rect)
        pygame.draw.ellipse(surf, (80, 235, 255), head_rect, max(6, int(9 * sx)))
        zf = font_badge.render("0 FILES", True, (255, 80, 120))
        surf.blit(zf, (head_cx - zf.get_width() // 2, head_cy + int(32 * sy)))
    else:
        pygame.draw.ellipse(surf, skin_color, head_rect)
        pygame.draw.ellipse(surf, OUTLINE, head_rect, max(6, int(10 * sx)))

    # Hair / Cap
    if kind == "Bro":
        cap_rect = pygame.Rect(head_cx - int(head_r * 0.94), head_cy - int(head_ry * 1.06), int(head_r * 1.88), int(head_ry * 0.85))
        pygame.draw.arc(surf, (235, 52, 68), cap_rect, 0.0, math.pi, max(16, int(34 * sx)))
        brim = pygame.Rect(head_cx - int(head_r * 1.32), head_cy - int(head_ry * 0.50), int(head_r * 0.68), int(head_ry * 0.25))
        pygame.draw.rect(surf, (205, 34, 48), brim, border_radius=10)
        pygame.draw.rect(surf, OUTLINE, brim, max(4, int(6 * sx)), border_radius=10)
    else:
        for ox in (-48, 0, 48):
            pts = [
                (head_cx + int(ox * sx) - int(24 * sx), head_cy - int(head_ry * 0.78)),
                (head_cx + int(ox * sx), head_cy - int(head_ry * 1.28)),
                (head_cx + int(ox * sx) + int(24 * sx), head_cy - int(head_ry * 0.78)),
            ]
            pygame.draw.polygon(surf, (92, 54, 34), pts)
            pygame.draw.polygon(surf, OUTLINE, pts, max(4, int(6 * sx)))

    # Eyes
    eye_y = head_cy - int(14 * sy)
    eye_dx = int(46 * sx)
    eye_r = int((34 if expression in ("panic", "startup", "zero_files") else 28) * sx)
    for side in (-1, 1):
        ex = head_cx + side * eye_dx
        pygame.draw.circle(surf, WHITE, (ex, eye_y), eye_r)
        pygame.draw.circle(surf, OUTLINE, (ex, eye_y), eye_r, max(4, int(6 * sx)))
        if kind == "Bro" and expression == "zero_files":
            pygame.draw.line(surf, (255, 80, 120), (ex - 11, eye_y - 11), (ex + 11, eye_y + 11), 6)
            pygame.draw.line(surf, (255, 80, 120), (ex + 11, eye_y - 11), (ex - 11, eye_y + 11), 6)
        else:
            p_r = max(5, int((8 if expression == "panic" else 12) * sx))
            px = ex + int(math.sin(t * 18) * 6) if expression == "startup" else ex
            pygame.draw.circle(surf, OUTLINE, (px, eye_y), p_r)
            pygame.draw.circle(surf, WHITE, (px - 4, eye_y - 4), max(2, p_r // 3))

    if kind == "Dude":
        pygame.draw.line(surf, OUTLINE, (head_cx - 16, eye_y), (head_cx + 16, eye_y), max(5, int(8 * sx)))

    # Eyebrows
    brow_y = eye_y - eye_r - int(14 * sy)
    for side in (-1, 1):
        bx = head_cx + side * eye_dx
        tilt = (-16 if expression == "panic" else (10 if expression == "deadpan" else -6)) * side
        pygame.draw.line(surf, OUTLINE, (bx - 26, brow_y - tilt), (bx + 26, brow_y + tilt), max(5, int(9 * sx)))

    # Mouth
    if kind == "Bro" and expression == "zero_files":
        return
    mouth_y = head_cy + int(48 * sy)
    if mouth_open > 0.12 or expression == "panic":
        mh = int((22 + mouth_open * 44 + (28 if expression == "panic" else 0)) * sy)
        mw = int((44 + mouth_open * 20) * sx)
        mrect = pygame.Rect(head_cx - mw // 2, mouth_y - mh // 2, mw, mh)
        pygame.draw.ellipse(surf, (195, 42, 68), mrect)
        pygame.draw.ellipse(surf, OUTLINE, mrect, max(4, int(6 * sx)))
    elif expression == "smug_ram":
        pygame.draw.arc(surf, OUTLINE, (head_cx - 38, mouth_y - 20, 76, 38), math.pi, 2 * math.pi, max(5, int(8 * sx)))
    else:
        pygame.draw.line(surf, OUTLINE, (head_cx - 32, mouth_y), (head_cx + 32, mouth_y), max(5, int(8 * sx)))


def _draw_error_popup(surf: pygame.Surface, font: pygame.font.Font, x: int, y: int, title: str, msg: str) -> None:
    rect = pygame.Rect(x, y, 420, 160)
    pygame.draw.rect(surf, (238, 242, 252), rect, border_radius=14)
    pygame.draw.rect(surf, OUTLINE, rect, width=6, border_radius=14)
    bar = pygame.Rect(x, y, 420, 48)
    pygame.draw.rect(surf, (225, 42, 74), bar, border_top_left_radius=14, border_top_right_radius=14)
    pygame.draw.rect(surf, OUTLINE, bar, width=5, border_top_left_radius=14, border_top_right_radius=14)
    surf.blit(font.render(title, True, WHITE), (x + 16, y + 10))
    surf.blit(font.render(msg, True, OUTLINE), (x + 18, y + 78))


def _draw_kinetic_caption(surf: pygame.Surface, font: pygame.font.Font, speaker: str, text: str) -> None:
    _v, _s, sp_color = SPEAKER_CONFIG[speaker]
    full_words = [f"{speaker}:"] + text.split()
    lines: list[list[str]] = []
    curr: list[str] = []
    for w in full_words:
        if sum(len(x) + 1 for x in curr) + len(w) > 22 and curr:
            lines.append(curr)
            curr = [w]
        else:
            curr.append(w)
    if curr:
        lines.append(curr)

    y_base = HEIGHT - 340 - max(0, len(lines) - 1) * 72
    for row_idx, words in enumerate(lines):
        word_surfs: list[tuple[pygame.Surface, pygame.Surface]] = []
        total_w = 0
        for w_idx, word in enumerate(words):
            is_speaker = row_idx == 0 and w_idx == 0
            clean = word.upper()
            if is_speaker:
                fg_col = sp_color
            elif clean in EMPHASIS_WORDS:
                fg_col = (255, 235, 65) if speaker != "System" else (255, 95, 130)
            else:
                fg_col = WHITE
            fg = font.render(word, True, fg_col)
            bg = font.render(word, True, OUTLINE)
            word_surfs.append((fg, bg))
            total_w += fg.get_width() + 16
        total_w = max(0, total_w - 16)
        x_cur = WIDTH // 2 - total_w // 2
        y_cur = y_base + row_idx * 74
        for fg, bg in word_surfs:
            for ox, oy in ((-5, 0), (5, 0), (0, -5), (0, 5), (-4, -4), (4, 4), (-4, 4), (4, -4)):
                surf.blit(bg, (x_cur + ox, y_cur + oy))
            surf.blit(fg, (x_cur, y_cur))
            x_cur += fg.get_width() + 16


def render_v2_episode(
    *,
    output_path: Path | str = Path("outputs/testing/comedy2d/bro_ram_v2.mp4"),
    cache_dir: Path | str = Path("outputs/cache/comedy2d/tts"),
) -> dict[str, Any]:
    """Render Bro Logic V2 at 1080x1920, 30 FPS with animated UI, impact frames, and kinetic captions."""
    t0 = time.perf_counter()
    pygame.init()
    pygame.font.init()

    cap_font = pygame.font.SysFont("arial", 60, bold=True)
    pop_font = pygame.font.SysFont("consolas", 30, bold=True)
    ui_title_font = pygame.font.SysFont("arial", 36, bold=True)
    ui_sub_font = pygame.font.SysFont("consolas", 24, bold=True)
    badge_font = pygame.font.SysFont("arial", 52, bold=True)

    resolved_out = Path(output_path).resolve()
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_client = FFmpegClient()
    ffmpeg_client.check_availability()
    encoder = ffmpeg_client.select_video_encoder()

    with tempfile.TemporaryDirectory(dir=resolved_out.parent, prefix=".comedy2d_v2_") as tmp_dir:
        work_dir = Path(tmp_dir)

        t_tts = time.perf_counter()
        timeline, total_duration_sec, max_gap_sec = synthesize_dialogue_first(Path(cache_dir).resolve())
        tts_elapsed = round(time.perf_counter() - t_tts, 3)

        sfx_cues = generate_sfx_cues(timeline, work_dir)
        master_wav = work_dir / "master.wav"
        mix_audio(timeline, sfx_cues, total_duration_sec, master_wav, ffmpeg_client)

        total_frames = max(1, int(round(total_duration_sec * FPS)))
        canvas = pygame.Surface((WIDTH, HEIGHT))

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
        rng = random.Random(99)
        prev_beat = ""
        beat_start_t = 0.0

        for frame_idx in range(total_frames):
            t_sec = frame_idx / float(FPS)
            active_line: TimedLine | None = None
            current_beat = timeline[0].beat
            for ln in timeline:
                if ln.start_sec <= t_sec <= ln.end_sec:
                    active_line = ln
                    current_beat = ln.beat
                    break
                if t_sec > ln.end_sec:
                    current_beat = ln.beat

            if current_beat != prev_beat:
                prev_beat = current_beat
                beat_start_t = t_sec
            local_t = max(0.0, t_sec - beat_start_t)

            mouth_val = 0.0
            if active_line is not None:
                local_f = min(len(active_line.rms_envelope) - 1, max(0, int((t_sec - active_line.start_sec) * FPS)))
                mouth_val = active_line.rms_envelope[local_f]

            # 2-frame impact flash on dramatic cuts (deleting & panic)
            is_impact_flash = current_beat in ("deleting", "panic") and local_t < (2.0 / FPS)
            if is_impact_flash:
                canvas.fill((255, 255, 255) if frame_idx % 2 == 0 else (255, 40, 75))
                proc.stdin.write(pygame.image.tobytes(canvas, "RGB"))
                continue

            shake_x = shake_y = 0
            if current_beat == "smug_ram":
                canvas.fill((20, 44, 88))
                _draw_speed_lines(canvas, WIDTH // 2, 780, (48, 125, 215), t_sec)
            elif current_beat == "deadpan":
                canvas.fill((34, 40, 58))
            elif current_beat == "flex":
                canvas.fill((26, 62, 110))
                _draw_speed_lines(canvas, 340, 820, (55, 165, 235), t_sec * 1.3)
            elif current_beat == "startup":
                canvas.fill((16, 86, 134))
                _draw_speed_lines(canvas, WIDTH // 2, 760, (95, 225, 255), t_sec * 1.8)
            elif current_beat == "deleting":
                canvas.fill((92, 18, 46) if (frame_idx // 3) % 2 == 0 else (54, 14, 40))
                shake_x, shake_y = rng.randint(-10, 10), rng.randint(-8, 8)
            elif current_beat == "panic":
                canvas.fill((150, 22, 34))
                _draw_speed_lines(canvas, WIDTH // 2, 760, (255, 100, 100), t_sec * 3.4)
                shake_x, shake_y = rng.randint(-20, 20), rng.randint(-18, 18)
            else:
                canvas.fill((14, 16, 24))
                # Dramatic spotlight cone for Zero Files punchline
                pygame.draw.polygon(canvas, (28, 34, 52), [(WIDTH // 2 - 90, 0), (WIDTH // 2 + 90, 0), (920, 1420), (160, 1420)])

            # Floor & desk horizon
            pygame.draw.rect(canvas, (14, 16, 26), (0, 1340 + shake_y, WIDTH, 600))
            pygame.draw.line(canvas, (70, 225, 255), (0, 1340 + shake_y), (WIDTH, 1340 + shake_y), 7)

            # Animated Computer UI in upper-middle zone on smug_ram / flex / deleting
            if current_beat in ("smug_ram", "flex", "deleting"):
                prog = min(1.0, 0.25 + local_t * 0.65) if current_beat == "smug_ram" else 1.0
                mode = "deleting" if current_beat == "deleting" else ("done" if current_beat == "flex" else "downloading")
                _draw_download_computer(
                    canvas,
                    ui_title_font,
                    ui_sub_font,
                    x=130 + shake_x,
                    y=150 + shake_y,
                    w=820,
                    h=300,
                    progress=prog,
                    mode=mode,
                    t=t_sec,
                )

            # Exaggerated anticipation/pop squash on beat entry + rhythmic bounce
            pop = math.exp(-local_t * 14.0) * 0.18
            bounce = abs(math.sin(t_sec * 11.0)) * 0.08 + pop

            if current_beat in ("smug_ram", "startup"):
                zoom = 1.48 if current_beat == "smug_ram" else 1.56 + 0.10 * math.sin(t_sec * 9.0)
                _draw_character(
                    canvas,
                    kind="Bro",
                    x=WIDTH // 2 + shake_x,
                    y=1310 + shake_y,
                    scale=zoom,
                    squash=(1.0 + bounce, 1.0 - bounce * 0.7),
                    expression=current_beat,
                    mouth_open=mouth_val if active_line and active_line.speaker == "Bro" else 0.0,
                    t=t_sec,
                    font_badge=badge_font,
                )
            elif current_beat in ("deadpan", "panic"):
                zoom = 1.48 if current_beat == "deadpan" else 1.66
                _draw_character(
                    canvas,
                    kind="Dude",
                    x=WIDTH // 2 + shake_x,
                    y=1310 + shake_y,
                    scale=zoom,
                    squash=(1.08 + pop, 0.92 - pop * 0.5) if current_beat == "panic" else (1.0 + pop * 0.5, 1.0 - pop * 0.4),
                    expression=current_beat,
                    mouth_open=mouth_val if active_line and active_line.speaker == "Dude" else 0.0,
                    t=t_sec,
                    font_badge=badge_font,
                )
            else:
                _draw_character(
                    canvas,
                    kind="Bro",
                    x=315 + shake_x,
                    y=1290 + shake_y,
                    scale=1.24,
                    squash=(1.0 + bounce * 0.6, 1.0 - bounce * 0.5) if current_beat != "zero_files" else (0.96, 1.04),
                    expression=current_beat,
                    mouth_open=mouth_val if active_line and active_line.speaker == "Bro" else 0.0,
                    t=t_sec,
                    font_badge=badge_font,
                )
                _draw_character(
                    canvas,
                    kind="Dude",
                    x=765 + shake_x,
                    y=1290 + shake_y,
                    scale=1.24,
                    squash=(1.0, 1.0),
                    expression="panic" if current_beat == "deleting" else "deadpan",
                    mouth_open=mouth_val if active_line and active_line.speaker == "Dude" else 0.0,
                    t=t_sec,
                    font_badge=badge_font,
                )

            if current_beat == "deleting":
                _draw_error_popup(canvas, pop_font, 80 + shake_x, 515 + int(math.sin(t_sec * 10) * 12), "SYSTEM.EXE", "DELETING BRAIN...")
                _draw_error_popup(canvas, pop_font, 580 + shake_x, 545 - int(math.cos(t_sec * 10) * 12), "WARNING", "LOW IQ DETECTED")
                for _ in range(5):
                    gy = rng.randint(80, 1300)
                    pygame.draw.rect(canvas, (255, 60, 180), (0, gy, WIDTH, rng.randint(6, 16)))
            elif current_beat == "zero_files":
                _draw_error_popup(canvas, pop_font, 330, 180, "BRAIN.SYS", "0 FILES FOUND _")

            if active_line is not None:
                _draw_kinetic_caption(canvas, cap_font, active_line.speaker, active_line.text)

            proc.stdin.write(pygame.image.tobytes(canvas, "RGB"))

        proc.stdin.close()
        stderr_data = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg failed ({ret}): {stderr_data[-500:]}")
        render_elapsed = round(time.perf_counter() - t_render, 3)

    pygame.quit()
    total_elapsed = round(time.perf_counter() - t0, 3)
    gaps_ms = [
        int(round((timeline[i + 1].start_sec - timeline[i].end_sec) * 1000))
        for i in range(len(timeline) - 1)
    ]
    result = {
        "title": "Bro Downloaded More RAM (V2)",
        "output_path": str(resolved_out),
        "resolution": [WIDTH, HEIGHT],
        "fps": FPS,
        "duration_seconds": total_duration_sec,
        "total_frames": total_frames,
        "dialogue_gaps_ms": gaps_ms,
        "max_dialogue_gap_ms": int(round(max_gap_sec * 1000)),
        "tts_time_seconds": tts_elapsed,
        "render_encode_time_seconds": render_elapsed,
        "total_production_time_seconds": total_elapsed,
    }
    meta_path = resolved_out.with_name(f"{resolved_out.stem}_metadata.json")
    meta_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(f"COMEDY2D_V2_RESULT={json.dumps(render_v2_episode())}")
