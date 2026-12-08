"""Standalone 2D comedy episode: 'Bro Fought His Sleep Paralysis Demon'."""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame
import soundfile as sf

from src.comedy2d.prototype_v2 import (
    FPS,
    HEIGHT,
    OUTLINE,
    SAMPLE_RATE,
    SPEAKER_CONFIG,
    TimedLine,
    WHITE,
    _cache_wav_path,
    _compute_rms_envelope,
    _measure_wav_duration,
    mix_audio,
)
from src.comedy2d.sun_switch import _draw_char_transformed
from src.tts.engine import KokoroTTS
from src.video.ffmpeg_client import FFmpegClient

WIDTH = 1080
HEIGHT = 1920

DEMON_VOICE = ("am_michael", 0.96, (255, 85, 115))

DEMON_SCRIPT: tuple[tuple[str, str, str], ...] = (
    ("Demon", "Mortal... I am your worst nightmare!", "loom_bed"),
    ("Bro", "Yooo! A free roommate! Pay half the rent!", "roommate_pop"),
    ("Demon", "Wait... you are NOT supposed to talk!", "confused_recoil"),
    ("Bro", "Hold still! Let's film a dance together!", "ringlight_dance"),
    ("Demon", "Stop! Why are you putting bunny ears on me?!", "bunny_ears"),
    ("Bro", "Come back! Tell me my zodiac sign!", "chase_closet"),
    ("Demon", "Nope! Keep the room! I live in the closet now!", "closet_lock"),
)


def _synthesize_script(
    cache_dir: Path,
    *,
    gap_sec: float = 0.14,
    punchline_gap_sec: float = 0.18,
    lead_in_sec: float = 0.06,
    tail_pad_sec: float = 0.45,
) -> tuple[list[TimedLine], float, float]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    tts: KokoroTTS | None = None
    timeline: list[TimedLine] = []
    cursor = lead_in_sec
    max_gap = 0.0

    try:
        for idx, (speaker, text, beat) in enumerate(DEMON_SCRIPT):
            voice, speed, _color = DEMON_VOICE if speaker == "Demon" else SPEAKER_CONFIG[speaker]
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
                    rms_envelope=_compute_rms_envelope(wav_path, fps=FPS),
                )
            )
            if idx < len(DEMON_SCRIPT) - 1:
                step_gap = punchline_gap_sec if idx == len(DEMON_SCRIPT) - 2 else gap_sec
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


def _generate_demon_sfx(timeline: list[TimedLine], work_dir: Path) -> list[tuple[float, Path]]:
    cues: list[tuple[float, Path]] = []

    def make_tone(dur: float, fn) -> np.ndarray:
        n = max(1, int(round(dur * SAMPLE_RATE)))
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        return fn(t)

    # 1. Spooky low drone on demon entrance
    drone = make_tone(0.95, lambda t: (np.sin(2 * np.pi * 68 * t) + 0.5 * np.sin(2 * np.pi * 102 * t)) * np.exp(-2.0 * t))
    cues.append((timeline[0].start_sec, _write_sfx(work_dir / "sfx_drone.wav", drone)))

    # 2. Upward cartoon boing when Bro pops up
    boing = make_tone(0.4, lambda t: np.sin(2 * np.pi * (240 + 480 * t) * t) * np.exp(-5.5 * t))
    cues.append((timeline[1].start_sec, _write_sfx(work_dir / "sfx_boing.wav", boing)))

    # 3. Upbeat ring-light synth pop
    pop = make_tone(0.35, lambda t: np.sin(2 * np.pi * 880 * t) * np.exp(-7 * t))
    cues.append((timeline[3].start_sec + 0.15, _write_sfx(work_dir / "sfx_pop.wav", pop)))

    # 4. Door slam + lock click on punchline
    slam = make_tone(0.45, lambda t: np.sin(2 * np.pi * np.cumsum(160 * np.exp(-10 * t) + 42) / SAMPLE_RATE) * np.exp(-6.5 * t))
    cues.append((timeline[6].start_sec, _write_sfx(work_dir / "sfx_slam.wav", slam)))
    return cues


def _draw_bedroom(surf: pygame.Surface, clock_font: pygame.font.Font, t: float, *, closet_locked: bool = False) -> None:
    """Detailed midnight bedroom with starry window, 3:00 AM clock, poster, bed, and closet."""
    surf.fill((18, 22, 42))
    # Wall wainscoting
    pygame.draw.rect(surf, (26, 30, 56), (0, 960, WIDTH, 380))
    pygame.draw.line(surf, OUTLINE, (0, 960), (WIDTH, 960), 6)

    # Starry window with moonlight beam
    win = pygame.Rect(110, 210, 290, 340)
    pygame.draw.rect(surf, (10, 14, 30), win, border_radius=12)
    pygame.draw.circle(surf, (245, 240, 190), (200, 300), 42)
    pygame.draw.circle(surf, (10, 14, 30), (218, 288), 36)  # crescent moon
    pygame.draw.rect(surf, (58, 66, 98), win, 10, border_radius=12)
    pygame.draw.line(surf, (58, 66, 98), (win.centerx, win.top), (win.centerx, win.bottom), 8)
    pygame.draw.line(surf, (58, 66, 98), (win.left, win.centery), (win.right, win.centery), 8)

    # Closet on the right
    closet = pygame.Rect(730, 340, 280, 1000)
    pygame.draw.rect(surf, (62, 46, 44), closet, border_radius=10)
    pygame.draw.rect(surf, OUTLINE, closet, 7, border_radius=10)
    pygame.draw.circle(surf, (235, 195, 70), (765, 860), 14)

    if closet_locked:
        # Wooden chair wedged under the knob + KEEP OUT sign!
        pygame.draw.line(surf, (150, 98, 52), (765, 870), (660, 1340), 16)
        sign = pygame.Rect(765, 560, 210, 110)
        pygame.draw.rect(surf, (255, 235, 80), sign, border_radius=10)
        pygame.draw.rect(surf, OUTLINE, sign, 5, border_radius=10)
        s1 = clock_font.render("HELP ME", True, (220, 35, 55))
        surf.blit(s1, (sign.centerx - s1.get_width() // 2, sign.centery - s1.get_height() // 2))

    # Bed on the left/center
    pygame.draw.rect(surf, (88, 54, 40), (70, 1080, 560, 260), border_radius=18)  # bed frame
    pygame.draw.rect(surf, OUTLINE, (70, 1080, 560, 260), 7, border_radius=18)
    pygame.draw.rect(surf, (45, 125, 215), (90, 1120, 520, 175), border_radius=18)  # blanket
    pygame.draw.rect(surf, OUTLINE, (90, 1120, 520, 175), 6, border_radius=18)
    pygame.draw.ellipse(surf, WHITE, (105, 1070, 170, 75))  # pillow

    # Nightstand with glowing 3:00 AM digital clock
    pygame.draw.rect(surf, (76, 50, 42), (460, 960, 170, 140), border_radius=10)
    pygame.draw.rect(surf, OUTLINE, (460, 960, 170, 140), 6, border_radius=10)
    pygame.draw.rect(surf, (16, 20, 32), (485, 910, 120, 54), border_radius=8)
    clk = clock_font.render("3:00", True, (255, 65, 85))
    surf.blit(clk, (545 - clk.get_width() // 2, 916))

    # Floor
    pygame.draw.rect(surf, (22, 18, 32), (0, 1340, WIDTH, 580))
    pygame.draw.line(surf, OUTLINE, (0, 1340), (WIDTH, 1340), 7)


def _draw_demon(
    surf: pygame.Surface,
    *,
    x: int,
    y: int,
    scale: float,
    mood: str,
    mouth_open: float,
    t: float,
    bunny_ears: bool = False,
) -> None:
    """Draw original horned sleep-paralysis demon with menacing vs terrified poses."""
    bob = math.sin(t * 7.0) * 14
    cy = y + int(bob)
    # Jagged shadowy cloak body
    pts = [
        (x - int(115 * scale), cy),
        (x - int(85 * scale), cy - int(270 * scale)),
        (x + int(85 * scale), cy - int(270 * scale)),
        (x + int(115 * scale), cy),
        (x + int(55 * scale), cy - int(40 * scale)),
        (x, cy + int(15 * scale)),
        (x - int(55 * scale), cy - int(40 * scale)),
    ]
    pygame.draw.polygon(surf, (44, 18, 56), pts)
    pygame.draw.polygon(surf, OUTLINE, pts, 8)

    # Clawed arms
    arm_lift = -95 if mood == "terrified" else 20
    for side in (-1, 1):
        ax0, ay0 = x + side * int(75 * scale), cy - int(210 * scale)
        ax1, ay1 = x + side * int(155 * scale), cy - int((210 - arm_lift) * scale)
        pygame.draw.line(surf, (44, 18, 56), (ax0, ay0), (ax1, ay1), max(8, int(16 * scale)))
        pygame.draw.circle(surf, (195, 45, 78), (ax1, ay1), max(10, int(18 * scale)))

    # Head + curved horns
    hx, hy = x, cy - int(355 * scale)
    hr = int(115 * scale)
    for side in (-1, 1):
        horn = [
            (hx + side * int(60 * scale), hy - int(80 * scale)),
            (hx + side * int(125 * scale), hy - int(185 * scale)),
            (hx + side * int(95 * scale), hy - int(55 * scale)),
        ]
        pygame.draw.polygon(surf, (195, 45, 78), horn)
        pygame.draw.polygon(surf, OUTLINE, horn, 6)

    pygame.draw.circle(surf, (62, 24, 74), (hx, hy), hr)
    pygame.draw.circle(surf, OUTLINE, (hx, hy), hr, 8)

    if bunny_ears:
        for side in (-1, 1):
            ear = pygame.Rect(hx + side * int(45 * scale) - int(26 * scale), hy - int(240 * scale), int(52 * scale), int(140 * scale))
            pygame.draw.ellipse(surf, (255, 145, 205), ear)
            pygame.draw.ellipse(surf, OUTLINE, ear, 6)

    # Glowing eyes (menacing red vs terrified wide white!)
    eye_y = hy - int(10 * scale)
    for side in (-1, 1):
        ex = hx + side * int(44 * scale)
        if mood == "scary":
            pygame.draw.circle(surf, (255, 45, 65), (ex, eye_y), int(26 * scale))
            pygame.draw.circle(surf, (255, 235, 80), (ex, eye_y), int(10 * scale))
            pygame.draw.line(surf, OUTLINE, (ex - 26, eye_y - 24 * side), (ex + 26, eye_y + 12 * side), 8)
        else:
            pygame.draw.circle(surf, WHITE, (ex, eye_y), int(34 * scale))
            pygame.draw.circle(surf, OUTLINE, (ex, eye_y), int(34 * scale), 6)
            pygame.draw.circle(surf, OUTLINE, (ex, eye_y), int(8 * scale))
            pygame.draw.line(surf, OUTLINE, (ex - 26, eye_y - 34 + 12 * side), (ex + 26, eye_y - 34 - 12 * side), 7)

    # Sweat drop when terrified
    if mood == "terrified":
        pygame.draw.circle(surf, (90, 215, 255), (hx + int(92 * scale), hy - int(40 * scale) + int((t * 90) % 40)), 14)

    # Mouth
    my = hy + int(48 * scale)
    if mouth_open > 0.12:
        mh = int((22 + mouth_open * 40) * scale)
        pygame.draw.ellipse(surf, (220, 35, 65), (hx - int(38 * scale), my - mh // 2, int(76 * scale), mh))
        pygame.draw.ellipse(surf, OUTLINE, (hx - int(38 * scale), my - mh // 2, int(76 * scale), mh), 5)
    else:
        pygame.draw.line(surf, OUTLINE, (hx - int(32 * scale), my), (hx + int(32 * scale), my), 6)


def _draw_caption(surf: pygame.Surface, font: pygame.font.Font, speaker: str, text: str) -> None:
    color = DEMON_VOICE[2] if speaker == "Demon" else SPEAKER_CONFIG[speaker][2]
    lines = textwrap.wrap(f"{speaker}: {text}", width=23)
    y_base = HEIGHT - 340 - max(0, len(lines) - 1) * 72
    for row_idx, line in enumerate(lines):
        y = y_base + row_idx * 74
        fg_col = color if row_idx == 0 else WHITE
        for ox, oy in ((-5, 0), (5, 0), (0, -5), (0, 5), (-4, -4), (4, 4), (-4, 4), (4, -4)):
            out_s = font.render(line, True, OUTLINE)
            surf.blit(out_s, (WIDTH // 2 - out_s.get_width() // 2 + ox, y + oy))
        fg_s = font.render(line, True, fg_col)
        surf.blit(fg_s, (WIDTH // 2 - fg_s.get_width() // 2, y))


def render_demon_episode(
    *,
    output_path: Path | str = Path("outputs/testing/comedy2d/bro_demon_v1.mp4"),
    cache_dir: Path | str = Path("outputs/cache/comedy2d/tts"),
) -> dict[str, Any]:
    """Synthesize dialogue & SFX, render 1080x1920@30fps demon comedy, and encode MP4."""
    t0 = time.perf_counter()
    pygame.init()
    pygame.font.init()

    cap_font = pygame.font.SysFont("arial", 58, bold=True)
    badge_font = pygame.font.SysFont("arial", 46, bold=True)
    clock_font = pygame.font.SysFont("consolas", 32, bold=True)

    resolved_out = Path(output_path).resolve()
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_client = FFmpegClient()
    ffmpeg_client.check_availability()
    encoder = ffmpeg_client.select_video_encoder()

    with tempfile.TemporaryDirectory(dir=resolved_out.parent, prefix=".demon2d_") as tmp_dir:
        work_dir = Path(tmp_dir)
        t_tts = time.perf_counter()
        timeline, total_duration_sec, max_gap_sec = _synthesize_script(Path(cache_dir).resolve())
        tts_elapsed = round(time.perf_counter() - t_tts, 3)

        sfx_cues = _generate_demon_sfx(timeline, work_dir)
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
        rng = random.Random(666)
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

            _draw_bedroom(canvas, clock_font, t_sec, closet_locked=(current_beat == "closet_lock"))
            pop = math.exp(-local_t * 14.0) * 0.16

            if current_beat == "loom_bed":
                # Bro sleeping in bed; towering demon looms over him
                _draw_char_transformed(
                    canvas, kind="Bro", x=250, y=1160, scale=1.05,
                    squash=(1.0, 1.0), angle_deg=-70.0, expression="deadpan",
                    mouth_open=0.0, t=t_sec, font_badge=badge_font,
                )
                _draw_demon(
                    canvas, x=710, y=1260, scale=1.42, mood="scary",
                    mouth_open=mouth_val, t=t_sec,
                )
            elif current_beat == "roommate_pop":
                # Bro rockets up excitedly with $500 RENT sign!
                _draw_char_transformed(
                    canvas, kind="Bro", x=310, y=1140 - int(pop * 120), scale=1.28,
                    squash=(1.06 + pop, 0.94), angle_deg=0.0, expression="smug_ram",
                    mouth_open=mouth_val, t=t_sec, font_badge=badge_font,
                )
                _draw_demon(
                    canvas, x=750, y=1280, scale=1.28, mood="terrified",
                    mouth_open=0.0, t=t_sec,
                )
            elif current_beat == "confused_recoil":
                _draw_char_transformed(
                    canvas, kind="Bro", x=290, y=1260, scale=1.24,
                    squash=(1.0, 1.0), angle_deg=0.0, expression="smug_ram",
                    mouth_open=0.0, t=t_sec, font_badge=badge_font,
                )
                _draw_demon(
                    canvas, x=740 + int(min(1.0, local_t * 2) * 40), y=1290, scale=1.25,
                    mood="terrified", mouth_open=mouth_val, t=t_sec,
                )
            elif current_beat == "ringlight_dance":
                # Glowing ring light + dancing Bro
                pygame.draw.circle(canvas, (235, 250, 255), (520, 620), 95, 16)
                pygame.draw.line(canvas, (150, 160, 180), (520, 715), (520, 1340), 10)
                hop = abs(math.sin(t_sec * 12.0)) * 55
                _draw_char_transformed(
                    canvas, kind="Bro", x=320, y=int(1280 - hop), scale=1.30,
                    squash=(1.08, 0.92), angle_deg=math.sin(t_sec * 10) * 12, expression="flex",
                    mouth_open=mouth_val, t=t_sec, font_badge=badge_font,
                )
                _draw_demon(
                    canvas, x=780, y=1300, scale=1.20, mood="terrified",
                    mouth_open=0.0, t=t_sec,
                )
            elif current_beat == "bunny_ears":
                _draw_char_transformed(
                    canvas, kind="Bro", x=300, y=1280, scale=1.26,
                    squash=(1.0, 1.0), angle_deg=0.0, expression="smug_ram",
                    mouth_open=0.0, t=t_sec, font_badge=badge_font,
                )
                _draw_demon(
                    canvas, x=740, y=1290, scale=1.26, mood="terrified",
                    mouth_open=mouth_val, t=t_sec, bunny_ears=True,
                )
            elif current_beat == "chase_closet":
                # Bro chasing demon toward the closet
                run_x = int(240 + min(1.0, local_t * 0.8) * 200)
                _draw_char_transformed(
                    canvas, kind="Bro", x=run_x, y=1270 - int(abs(math.sin(t_sec * 14)) * 50), scale=1.26,
                    squash=(1.08, 0.92), angle_deg=-10.0, expression="flex",
                    mouth_open=mouth_val, t=t_sec, font_badge=badge_font,
                )
                _draw_demon(
                    canvas, x=run_x + 360, y=1290, scale=1.12, mood="terrified",
                    mouth_open=0.2, t=t_sec, bunny_ears=True,
                )
            else:  # closet_lock punchline
                # Demon locked inside shaking closet; Bro waving outside
                _draw_char_transformed(
                    canvas, kind="Bro", x=360, y=1290, scale=1.36,
                    squash=(1.0 + pop, 1.0 - pop * 0.5), angle_deg=0.0, expression="smug_ram",
                    mouth_open=0.0, t=t_sec, font_badge=badge_font,
                )

            if active_line is not None:
                _draw_caption(canvas, cap_font, active_line.speaker, active_line.text)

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
        "title": "Bro Fought His Sleep Paralysis Demon",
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
        "script": [{"speaker": l.speaker, "text": l.text, "start_sec": l.start_sec, "end_sec": l.end_sec} for l in timeline],
    }
    meta_path = resolved_out.with_name(f"{resolved_out.stem}_metadata.json")
    meta_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(f"DEMON_RESULT={json.dumps(render_demon_episode())}")
