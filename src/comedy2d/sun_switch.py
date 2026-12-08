"""Standalone 2D physical comedy episode: 'Bro Turned Off the Sun'."""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import tempfile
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
    _draw_character,
    _draw_kinetic_caption,
    _measure_wav_duration,
    mix_audio,
)
from src.tts.engine import KokoroTTS
from src.video.ffmpeg_client import FFmpegClient

WIDTH = 1080
HEIGHT = 1920

SUN_SCRIPT: tuple[tuple[str, str, str], ...] = (
    ("Bro", "Ooh, a giant switch labeled SUN!", "discover_switch"),
    ("Dude", "Bro, do NOT touch that!", "slam_off"),
    ("Bro", "Oops. Why did everything turn off?", "lights_out"),
    ("Dude", "Turn it back on! I'm freezing!", "freeze_joke"),
    ("Bro", "Uh... the handle just snapped off.", "snapped_handle"),
    ("Dude", "BRO! FIX THE SUN RIGHT NOW!", "dark_panic"),
    ("Bro", "Relax! I taped my phone flashlight to the sky!", "phone_sun"),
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
        for idx, (speaker, text, beat) in enumerate(SUN_SCRIPT):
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
            if idx < len(SUN_SCRIPT) - 1:
                step_gap = punchline_gap_sec if idx == len(SUN_SCRIPT) - 2 else gap_sec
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


def _generate_sun_sfx(timeline: list[TimedLine], work_dir: Path) -> list[tuple[float, Path]]:
    cues: list[tuple[float, Path]] = []

    def make_tone(dur: float, fn) -> np.ndarray:
        n = max(1, int(round(dur * SAMPLE_RATE)))
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        return fn(t)

    # 1. Heavy mechanical breaker clunk + power-down sweep
    clunk = make_tone(0.85, lambda t: np.sin(2 * np.pi * np.cumsum(380 * np.exp(-5 * t) + 45) / SAMPLE_RATE) * np.exp(-3 * t))
    cues.append((timeline[1].start_sec + 0.45, _write_sfx(work_dir / "sfx_clunk.wav", clunk)))

    # 2. Trip & crash thud in the dark
    crash = make_tone(0.45, lambda t: np.sin(2 * np.pi * np.cumsum(160 * np.exp(-9 * t) + 40) / SAMPLE_RATE) * np.exp(-6 * t))
    cues.append((timeline[2].start_sec + 0.35, _write_sfx(work_dir / "sfx_crash.wav", crash)))

    # 3. Shivering icy chime
    ice = make_tone(0.65, lambda t: np.sin(2 * np.pi * (1480 + 180 * np.sin(2 * np.pi * 22 * t)) * t) * np.exp(-3.5 * t))
    cues.append((timeline[3].start_sec, _write_sfx(work_dir / "sfx_ice.wav", ice)))

    # 4. Snap crack
    snap = make_tone(0.22, lambda t: np.sign(np.sin(2 * np.pi * 620 * t)) * np.exp(-16 * t))
    cues.append((timeline[4].start_sec + 0.3, _write_sfx(work_dir / "sfx_snap.wav", snap)))

    # 5. Tiny phone click / tape rip on punchline
    click = make_tone(0.3, lambda t: np.sin(2 * np.pi * 1760 * t) * np.exp(-12 * t))
    cues.append((timeline[6].start_sec + 0.5, _write_sfx(work_dir / "sfx_click.wav", click)))
    return cues


def _draw_char_transformed(
    dest: pygame.Surface,
    *,
    kind: str,
    x: int,
    y: int,
    scale: float,
    squash: tuple[float, float],
    angle_deg: float = 0.0,
    expression: str,
    mouth_open: float,
    t: float,
    font_badge: pygame.font.Font,
) -> None:
    """Render character on an offscreen sprite and rotate/place for physical comedy poses."""
    sprite = pygame.Surface((760, 960), pygame.SRCALPHA)
    _draw_character(
        sprite,
        kind=kind,
        x=380,
        y=680,
        scale=scale,
        squash=squash,
        expression=expression,
        mouth_open=mouth_open,
        t=t,
        font_badge=font_badge,
    )
    if abs(angle_deg) > 0.5:
        sprite = pygame.transform.rotate(sprite, angle_deg)
    rect = sprite.get_rect(center=(x, y - 220))
    dest.blit(sprite, rect.topleft)


def _draw_sun_breaker(
    surf: pygame.Surface,
    font: pygame.font.Font,
    *,
    x: int,
    y: int,
    is_on: bool,
    snapped: bool = False,
) -> None:
    """Draw the giant red SUN POWER breaker pedestal."""
    # Pedestal & breaker box
    pygame.draw.rect(surf, (78, 88, 112), (x - 85, y - 340, 170, 340), border_radius=16)
    pygame.draw.rect(surf, OUTLINE, (x - 85, y - 340, 170, 340), 7, border_radius=16)

    sign = pygame.Rect(x - 72, y - 322, 144, 54)
    pygame.draw.rect(surf, (255, 225, 50) if is_on else (225, 45, 70), sign, border_radius=8)
    pygame.draw.rect(surf, OUTLINE, sign, 4, border_radius=8)
    lbl = font.render("SUN: ON" if is_on else "SUN: OFF", True, OUTLINE if is_on else WHITE)
    surf.blit(lbl, (sign.centerx - lbl.get_width() // 2, sign.centery - lbl.get_height() // 2))

    # Lever slot
    pygame.draw.rect(surf, (24, 28, 42), (x - 18, y - 240, 36, 150), border_radius=10)
    if not snapped:
        knob_y = y - 215 if is_on else y - 115
        pygame.draw.line(surf, (190, 200, 215), (x, y - 165), (x + 75, knob_y), 14)
        pygame.draw.circle(surf, (235, 45, 65), (x + 75, knob_y), 26)
        pygame.draw.circle(surf, OUTLINE, (x + 75, knob_y), 26, 5)


def _draw_penguin(surf: pygame.Surface, x: int, y: int, t: float) -> None:
    """Visual gag helper: tiny penguin sliding past frozen Dude."""
    pygame.draw.ellipse(surf, (30, 36, 52), (x - 36, y - 95, 72, 95))
    pygame.draw.ellipse(surf, WHITE, (x - 22, y - 75, 44, 65))
    pygame.draw.polygon(surf, (255, 165, 40), [(x + 28, y - 70), (x + 56, y - 62), (x + 28, y - 54)])
    pygame.draw.circle(surf, WHITE, (x + 12, y - 74), 7)
    pygame.draw.circle(surf, OUTLINE, (x + 14, y - 74), 3)


def render_sun_episode(
    *,
    output_path: Path | str = Path("outputs/testing/comedy2d/bro_sun_v1.mp4"),
    cache_dir: Path | str = Path("outputs/cache/comedy2d/tts"),
) -> dict[str, Any]:
    """Synthesize dialogue & SFX, render 1080x1920@30fps physical comedy, and encode MP4."""
    t0 = time.perf_counter()
    pygame.init()
    pygame.font.init()

    cap_font = pygame.font.SysFont("arial", 60, bold=True)
    badge_font = pygame.font.SysFont("arial", 46, bold=True)
    sign_font = pygame.font.SysFont("arial", 28, bold=True)
    zzz_font = pygame.font.SysFont("arial", 54, bold=True)

    resolved_out = Path(output_path).resolve()
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_client = FFmpegClient()
    ffmpeg_client.check_availability()
    encoder = ffmpeg_client.select_video_encoder()

    with tempfile.TemporaryDirectory(dir=resolved_out.parent, prefix=".sun2d_") as tmp_dir:
        work_dir = Path(tmp_dir)
        t_tts = time.perf_counter()
        timeline, total_duration_sec, max_gap_sec = _synthesize_script(Path(cache_dir).resolve())
        tts_elapsed = round(time.perf_counter() - t_tts, 3)

        sfx_cues = _generate_sun_sfx(timeline, work_dir)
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
        rng = random.Random(303)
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

            sun_is_on = current_beat == "discover_switch" or (current_beat == "slam_off" and local_t < 0.45)

            # Sky & Dramatic Lighting Cut
            if sun_is_on:
                canvas.fill((78, 195, 250))
                # Fluffy clouds + happy glowing sun
                pygame.draw.ellipse(canvas, WHITE, (100 + int(t_sec * 18), 260, 260, 95))
                pygame.draw.ellipse(canvas, WHITE, (620 - int(t_sec * 14), 340, 290, 105))
                pygame.draw.circle(canvas, (255, 220, 45), (840, 240), 125)
                pygame.draw.circle(canvas, OUTLINE, (840, 240), 125, 7)
                # Green hills & park ground
                pygame.draw.ellipse(canvas, (72, 185, 92), (-140, 1140, 760, 380))
                pygame.draw.ellipse(canvas, (58, 165, 82), (420, 1170, 820, 360))
                pygame.draw.rect(canvas, (62, 175, 86), (0, 1320, WIDTH, 600))
            else:
                # Pitch dark blackout!
                canvas.fill((8, 10, 22))
                # Sleeping gray sun with Zzz (Visual Joke!)
                if current_beat in ("slam_off", "lights_out"):
                    pygame.draw.circle(canvas, (72, 78, 98), (840, 240), 110)
                    pygame.draw.circle(canvas, OUTLINE, (840, 240), 110, 6)
                    zzz = zzz_font.render("Zzz...", True, (150, 190, 255))
                    canvas.blit(zzz, (760, 90 - int(math.sin(t_sec * 4) * 14)))
                pygame.draw.rect(canvas, (14, 18, 34), (0, 1320, WIDTH, 600))

            pygame.draw.line(canvas, OUTLINE, (0, 1320), (WIDTH, 1320), 7)

            # Flashlight / Phone spotlight cones in dark beats
            if current_beat in ("freeze_joke", "dark_panic"):
                cone_x = 800 + int(math.sin(t_sec * 8) * 35)
                pygame.draw.polygon(canvas, (36, 46, 74), [(260, 980), (cone_x, 580), (cone_x, 1400)])
            elif current_beat == "phone_sun":
                # Visual Punchline: Tiny smartphone taped to sky!
                pygame.draw.polygon(canvas, (45, 52, 78), [(540, 260), (240, 1340), (840, 1340)])
                pygame.draw.rect(canvas, (30, 35, 50), (505, 180, 70, 110), border_radius=12)
                pygame.draw.rect(canvas, (175, 185, 195), (470, 215, 140, 24), border_radius=4)  # duct tape
                pygame.draw.circle(canvas, (255, 250, 180), (540, 265), 24)

            shake_x = rng.randint(-12, 12) if current_beat == "dark_panic" else 0
            shake_y = rng.randint(-10, 10) if current_beat == "dark_panic" else 0
            pop = math.exp(-local_t * 14.0) * 0.16

            # Beat-by-beat physical comedy choreography
            if current_beat == "discover_switch":
                _draw_sun_breaker(canvas, sign_font, x=800, y=1320, is_on=True)
                run_x = int(200 + min(1.0, local_t * 0.8) * 240)
                hop = abs(math.sin(t_sec * 12.0)) * 55
                _draw_char_transformed(
                    canvas, kind="Bro", x=run_x, y=int(1280 - hop), scale=1.35,
                    squash=(1.06, 0.94), angle_deg=-8.0, expression="smug_ram",
                    mouth_open=mouth_val, t=t_sec, font_badge=badge_font,
                )
            elif current_beat == "slam_off":
                _draw_sun_breaker(canvas, sign_font, x=780, y=1320, is_on=sun_is_on)
                # Bro leaps into the air and slams the switch!
                jump_arc = math.sin(min(1.0, local_t / 0.9) * math.pi) * 280
                _draw_char_transformed(
                    canvas, kind="Bro", x=620, y=int(1260 - jump_arc), scale=1.32,
                    squash=(0.90, 1.14), angle_deg=-18.0, expression="flex",
                    mouth_open=0.0, t=t_sec, font_badge=badge_font,
                )
                _draw_char_transformed(
                    canvas, kind="Dude", x=250, y=1280, scale=1.32,
                    squash=(1.08 + pop, 0.92), angle_deg=6.0, expression="panic",
                    mouth_open=mouth_val, t=t_sec, font_badge=badge_font,
                )
            elif current_beat == "lights_out":
                _draw_sun_breaker(canvas, sign_font, x=830, y=1320, is_on=False)
                # Dude trips & falls flat upside-down/sideways in the dark!
                fall_angle = min(82.0, local_t * 160.0)
                _draw_char_transformed(
                    canvas, kind="Dude", x=300, y=1340, scale=1.28,
                    squash=(1.12, 0.88), angle_deg=fall_angle, expression="panic",
                    mouth_open=0.2, t=t_sec, font_badge=badge_font,
                )
                _draw_char_transformed(
                    canvas, kind="Bro", x=600, y=1280, scale=1.34,
                    squash=(1.0 + pop, 1.0 - pop * 0.5), angle_deg=0.0, expression="startup",
                    mouth_open=mouth_val, t=t_sec, font_badge=badge_font,
                )
            elif current_beat == "freeze_joke":
                # Dude shivering inside a giant translucent cyan ice block + penguin!
                shiver = int(math.sin(t_sec * 42.0) * 10)
                _draw_char_transformed(
                    canvas, kind="Dude", x=660 + shiver, y=1270, scale=1.38,
                    squash=(1.0, 1.0), expression="panic",
                    mouth_open=mouth_val, t=t_sec, font_badge=badge_font,
                )
                ice = pygame.Surface((420, 620), pygame.SRCALPHA)
                pygame.draw.rect(ice, (110, 235, 255, 130), (0, 0, 420, 620), border_radius=24)
                pygame.draw.rect(ice, (210, 250, 255, 220), (0, 0, 420, 620), 8, border_radius=24)
                canvas.blit(ice, (450 + shiver, 700))
                px = int(120 + (local_t * 240) % 900)
                _draw_penguin(canvas, px, 1325, t_sec)
            elif current_beat == "snapped_handle":
                _draw_sun_breaker(canvas, sign_font, x=790, y=1320, is_on=False, snapped=True)
                _draw_char_transformed(
                    canvas, kind="Bro", x=420, y=1280, scale=1.45,
                    squash=(1.0 + pop, 1.0 - pop * 0.5), angle_deg=4.0, expression="deadpan",
                    mouth_open=mouth_val, t=t_sec, font_badge=badge_font,
                )
                # Snapped lever handle in Bro's hand
                pygame.draw.line(canvas, (190, 200, 215), (560, 1020), (620, 940), 14)
                pygame.draw.circle(canvas, (235, 45, 65), (620, 940), 26)
            elif current_beat == "dark_panic":
                _draw_char_transformed(
                    canvas, kind="Dude", x=540 + shake_x, y=1290 + shake_y, scale=1.62,
                    squash=(1.10 + pop, 0.90), angle_deg=math.sin(t_sec * 24) * 5.0, expression="panic",
                    mouth_open=mouth_val, t=t_sec, font_badge=badge_font,
                )
            else:  # phone_sun punchline
                _draw_char_transformed(
                    canvas, kind="Bro", x=330, y=1290, scale=1.34,
                    squash=(1.05, 0.95), angle_deg=0.0, expression="smug_ram",
                    mouth_open=mouth_val, t=t_sec, font_badge=badge_font,
                )
                _draw_char_transformed(
                    canvas, kind="Dude", x=740, y=1290, scale=1.34,
                    squash=(1.0, 1.0), angle_deg=0.0, expression="deadpan",
                    mouth_open=0.0, t=t_sec, font_badge=badge_font,
                )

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
        "title": "Bro Turned Off the Sun",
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
    print(f"SUN_RESULT={json.dumps(render_sun_episode())}")
