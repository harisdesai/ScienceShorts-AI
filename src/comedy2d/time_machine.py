"""Standalone 2D comedy episode: 'Bro Bought a $1 Time Machine'."""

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
    _draw_error_popup,
    _draw_kinetic_caption,
    _draw_speed_lines,
    _measure_wav_duration,
    mix_audio,
)
from src.tts.engine import KokoroTTS
from src.video.ffmpeg_client import FFmpegClient

WIDTH = 1080
HEIGHT = 1920

TIME_MACHINE_SCRIPT: tuple[tuple[str, str, str], ...] = (
    ("Bro", "I bought a time machine for one dollar!", "hook_box"),
    ("Dude", "Bro, that's a toaster taped to a box.", "skeptic_box"),
    ("Bro", "Watch this! Next stop, the future!", "portal_launch"),
    ("Bro", "Wait... why is there a giant dinosaur?!", "dino_era"),
    ("Dude", "Hit reverse! Why are we in three thousand?!", "cyber_3000"),
    ("Dude", "Bro, where did we land now?!", "five_mins_ago"),
    ("Bro", "I went back five minutes... and bought two!", "two_machines"),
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
        for idx, (speaker, text, beat) in enumerate(TIME_MACHINE_SCRIPT):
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
            if idx < len(TIME_MACHINE_SCRIPT) - 1:
                step_gap = punchline_gap_sec if idx == len(TIME_MACHINE_SCRIPT) - 2 else gap_sec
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


def _generate_time_sfx(timeline: list[TimedLine], work_dir: Path) -> list[tuple[float, Path]]:
    cues: list[tuple[float, Path]] = []

    def make_tone(dur: float, fn) -> np.ndarray:
        n = max(1, int(round(dur * SAMPLE_RATE)))
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        return fn(t)

    # 1. Cash register / ding on "$1"
    ding = make_tone(0.4, lambda t: np.sin(2 * np.pi * 1318.5 * t) * np.exp(-7 * t))
    cues.append((timeline[0].start_sec + 0.25, _write_sfx(work_dir / "sfx_cash.wav", ding)))

    # 2. Portal warp whoosh on launch
    warp = make_tone(0.9, lambda t: np.sin(2 * np.pi * np.cumsum(180 + 620 * t + 80 * np.sin(2 * np.pi * 14 * t)) / SAMPLE_RATE) * np.exp(-2.0 * t))
    cues.append((timeline[2].start_sec + 0.3, _write_sfx(work_dir / "sfx_warp.wav", warp)))

    # 3. Dino roar low brassy rumble
    roar = make_tone(0.85, lambda t: (np.sin(2 * np.pi * (95 - 30 * t) * t) + 0.4 * np.sin(2 * np.pi * 142 * t)) * np.exp(-2.2 * t))
    cues.append((timeline[3].start_sec, _write_sfx(work_dir / "sfx_roar.wav", roar)))

    # 4. Cyber laser zip
    laser = make_tone(0.65, lambda t: np.sin(2 * np.pi * np.cumsum(1400 * np.exp(-4.5 * t) + 200) / SAMPLE_RATE) * np.exp(-3.0 * t))
    cues.append((timeline[4].start_sec, _write_sfx(work_dir / "sfx_laser.wav", laser)))

    # 5. Rewind pop + punchline rimshot
    pop = make_tone(0.35, lambda t: np.sin(2 * np.pi * (240 + 500 * t) * t) * np.exp(-6.0 * t))
    cues.append((timeline[6].start_sec + 0.2, _write_sfx(work_dir / "sfx_punch.wav", pop)))
    return cues


def _draw_cheap_time_machine(
    surf: pygame.Surface,
    font: pygame.font.Font,
    *,
    x: int,
    y: int,
    scale: float = 1.0,
    wobble: float = 0.0,
) -> None:
    """Draw a ridiculously cheap cardboard box taped to a toaster with a $1 tag."""
    w, h = int(260 * scale), int(300 * scale)
    bx, by = x - w // 2, y - h + int(wobble)
    box = pygame.Rect(bx, by, w, h)
    pygame.draw.rect(surf, (196, 148, 92), box, border_radius=12)
    pygame.draw.rect(surf, OUTLINE, box, 7, border_radius=12)

    # Duct tape X strips
    pygame.draw.line(surf, (175, 185, 195), (bx + 20, by + 22), (bx + w - 20, by + h - 22), max(8, int(14 * scale)))
    pygame.draw.line(surf, (175, 185, 195), (bx + w - 20, by + 22), (bx + 20, by + h - 22), max(8, int(14 * scale)))

    # Toaster strapped on top
    tw, th = int(140 * scale), int(90 * scale)
    toaster = pygame.Rect(x - tw // 2, by - th + 12, tw, th)
    pygame.draw.rect(surf, (210, 218, 228), toaster, border_radius=16)
    pygame.draw.rect(surf, OUTLINE, toaster, 6, border_radius=16)
    pygame.draw.rect(surf, (40, 44, 58), (toaster.x + 24, toaster.y + 18, tw - 48, 14), border_radius=4)

    # Giant red GO button + $1 price tag
    pygame.draw.circle(surf, (235, 45, 65), (x, by + int(h * 0.48)), max(16, int(28 * scale)))
    pygame.draw.circle(surf, OUTLINE, (x, by + int(h * 0.48)), max(16, int(28 * scale)), 5)

    tag = pygame.Rect(bx + w - int(95 * scale), by + 16, int(86 * scale), int(48 * scale))
    pygame.draw.rect(surf, (255, 230, 55), tag, border_radius=8)
    pygame.draw.rect(surf, OUTLINE, tag, 4, border_radius=8)
    t_surf = font.render("$1", True, OUTLINE)
    surf.blit(t_surf, (tag.centerx - t_surf.get_width() // 2, tag.centery - t_surf.get_height() // 2))


def _draw_portal(surf: pygame.Surface, cx: int, cy: int, radius: int, t: float) -> None:
    colors = ((30, 225, 255), (190, 65, 255), (255, 70, 140), (140, 255, 215))
    for idx, col in enumerate(colors):
        r = max(20, int(radius * (1.0 - idx * 0.20) + math.sin(t * 12 + idx) * 14))
        pygame.draw.circle(surf, col, (cx, cy), r, width=18)
    pygame.draw.circle(surf, WHITE, (cx, cy), max(18, int(radius * 0.24 + math.cos(t * 16) * 8)))


def _draw_dino_backdrop(surf: pygame.Surface, t: float, shake_x: int, shake_y: int) -> None:
    surf.fill((225, 118, 52))
    # Volcano cone & lava glow
    pygame.draw.polygon(surf, (92, 54, 48), [(80, 1340), (340, 480), (500, 480), (760, 1340)])
    pygame.draw.circle(surf, (255, 185, 45), (420 + int(math.sin(t * 9) * 8), 440), 55)
    # Giant cartoon T-Rex head looming on the right
    dx, dy = 820 + shake_x, 520 + int(math.sin(t * 8) * 18) + shake_y
    pygame.draw.rect(surf, (58, 175, 78), (dx - 170, dy - 120, 320, 170), border_radius=36)
    pygame.draw.rect(surf, OUTLINE, (dx - 170, dy - 120, 320, 170), 8, border_radius=36)
    # Jaw + teeth
    jaw_y = dy + 50 + int(abs(math.sin(t * 10)) * 45)
    pygame.draw.rect(surf, (48, 150, 66), (dx - 130, jaw_y, 240, 65), border_radius=18)
    pygame.draw.rect(surf, OUTLINE, (dx - 130, jaw_y, 240, 65), 7, border_radius=18)
    for tx in range(dx - 110, dx + 90, 42):
        pygame.draw.polygon(surf, WHITE, [(tx, dy + 46), (tx + 16, dy + 82), (tx + 32, dy + 46)])
    pygame.draw.circle(surf, (255, 235, 65), (dx - 65, dy - 55), 26)
    pygame.draw.circle(surf, OUTLINE, (dx - 65, dy - 55), 11)


def _draw_cyber_3000_backdrop(surf: pygame.Surface, font: pygame.font.Font, t: float) -> None:
    surf.fill((18, 12, 46))
    # Neon skyscrapers
    for bx, bw, bh, col in ((40, 170, 820, (34, 24, 92)), (240, 190, 960, (46, 22, 108)), (670, 180, 900, (34, 24, 92)), (880, 160, 780, (54, 26, 118))):
        rect = pygame.Rect(bx, 1340 - bh, bw, bh)
        pygame.draw.rect(surf, col, rect)
        pygame.draw.rect(surf, (60, 235, 255), rect, 4)
    # Flying neon hover-car zipping across
    cx = int((t * 620) % (WIDTH + 300)) - 150
    pygame.draw.rect(surf, (255, 65, 165), (cx, 310, 180, 56), border_radius=18)
    pygame.draw.rect(surf, WHITE, (cx + 25, 322, 70, 22), border_radius=6)
    badge = font.render("YEAR 3000", True, (65, 255, 230))
    surf.blit(badge, (WIDTH // 2 - badge.get_width() // 2, 150))


def render_time_machine_episode(
    *,
    output_path: Path | str = Path("outputs/testing/comedy2d/bro_time_machine_v1.mp4"),
    cache_dir: Path | str = Path("outputs/cache/comedy2d/tts"),
) -> dict[str, Any]:
    """Synthesize dialogue & SFX, render 1080x1920@30fps frames, and encode MP4."""
    t0 = time.perf_counter()
    pygame.init()
    pygame.font.init()

    cap_font = pygame.font.SysFont("arial", 60, bold=True)
    badge_font = pygame.font.SysFont("arial", 48, bold=True)
    tag_font = pygame.font.SysFont("arial", 34, bold=True)
    pop_font = pygame.font.SysFont("consolas", 30, bold=True)

    resolved_out = Path(output_path).resolve()
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_client = FFmpegClient()
    ffmpeg_client.check_availability()
    encoder = ffmpeg_client.select_video_encoder()

    with tempfile.TemporaryDirectory(dir=resolved_out.parent, prefix=".tm2d_") as tmp_dir:
        work_dir = Path(tmp_dir)
        t_tts = time.perf_counter()
        timeline, total_duration_sec, max_gap_sec = _synthesize_script(Path(cache_dir).resolve())
        tts_elapsed = round(time.perf_counter() - t_tts, 3)

        sfx_cues = _generate_time_sfx(timeline, work_dir)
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
        rng = random.Random(77)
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

            # 2-frame white flash on portal jumps
            if current_beat in ("dino_era", "cyber_3000", "five_mins_ago") and local_t < (2.0 / FPS):
                canvas.fill((210, 250, 255) if frame_idx % 2 == 0 else (255, 140, 240))
                proc.stdin.write(pygame.image.tobytes(canvas, "RGB"))
                continue

            shake_x = shake_y = 0
            if current_beat in ("hook_box", "skeptic_box", "five_mins_ago", "two_machines"):
                canvas.fill((36, 48, 78))
                if current_beat == "hook_box":
                    _draw_speed_lines(canvas, 380, 820, (55, 130, 210), t_sec)
            elif current_beat == "portal_launch":
                canvas.fill((26, 22, 62))
                _draw_speed_lines(canvas, WIDTH // 2, 720, (190, 75, 255), t_sec * 2.5)
                shake_x, shake_y = rng.randint(-10, 10), rng.randint(-10, 10)
            elif current_beat == "dino_era":
                shake_x, shake_y = rng.randint(-14, 14), rng.randint(-12, 12)
                _draw_dino_backdrop(canvas, t_sec, shake_x, shake_y)
            else:  # cyber_3000
                shake_x, shake_y = rng.randint(-8, 8), rng.randint(-8, 8)
                _draw_cyber_3000_backdrop(canvas, badge_font, t_sec)

            # Floor
            pygame.draw.rect(canvas, (18, 22, 34), (0, 1340 + shake_y, WIDTH, 600))
            pygame.draw.line(canvas, (70, 225, 255), (0, 1340 + shake_y), (WIDTH, 1340 + shake_y), 7)

            pop = math.exp(-local_t * 14.0) * 0.16
            bounce = abs(math.sin(t_sec * 11.0)) * 0.08 + pop

            if current_beat == "hook_box":
                _draw_cheap_time_machine(canvas, tag_font, x=750 + shake_x, y=1330 + shake_y, scale=1.28, wobble=math.sin(t_sec * 10) * 8)
                _draw_character(
                    canvas, kind="Bro", x=340 + shake_x, y=1310 + shake_y, scale=1.42,
                    squash=(1.0 + bounce, 1.0 - bounce * 0.7), expression="smug_ram",
                    mouth_open=mouth_val, t=t_sec, font_badge=badge_font,
                )
            elif current_beat == "skeptic_box":
                _draw_cheap_time_machine(canvas, tag_font, x=260 + shake_x, y=1330 + shake_y, scale=1.05)
                _draw_character(
                    canvas, kind="Dude", x=680 + shake_x, y=1310 + shake_y, scale=1.52,
                    squash=(1.0 + pop * 0.5, 1.0 - pop * 0.4), expression="deadpan",
                    mouth_open=mouth_val, t=t_sec, font_badge=badge_font,
                )
            elif current_beat == "portal_launch":
                _draw_portal(canvas, WIDTH // 2 + shake_x, 620 + shake_y, int(230 + local_t * 120), t_sec)
                _draw_cheap_time_machine(canvas, tag_font, x=WIDTH // 2 + shake_x, y=1330 + shake_y, scale=1.15, wobble=math.sin(t_sec * 24) * 12)
                _draw_character(
                    canvas, kind="Bro", x=280 + shake_x, y=1300 + shake_y, scale=1.35,
                    squash=(1.08 + bounce, 0.92 - bounce * 0.5), expression="flex",
                    mouth_open=mouth_val, t=t_sec, font_badge=badge_font,
                )
            elif current_beat in ("dino_era", "cyber_3000"):
                _draw_portal(canvas, 170 + shake_x, 520 + shake_y, 130, t_sec)
                _draw_character(
                    canvas, kind="Bro", x=310 + shake_x, y=1300 + shake_y, scale=1.32,
                    squash=(1.0 + bounce, 1.0 - bounce * 0.6), expression="panic",
                    mouth_open=mouth_val if active_line and active_line.speaker == "Bro" else 0.0,
                    t=t_sec, font_badge=badge_font,
                )
                _draw_character(
                    canvas, kind="Dude", x=690 + shake_x, y=1300 + shake_y, scale=1.32,
                    squash=(1.0 + bounce * 0.8, 1.0 - bounce * 0.5), expression="panic",
                    mouth_open=mouth_val if active_line and active_line.speaker == "Dude" else 0.0,
                    t=t_sec, font_badge=badge_font,
                )
            elif current_beat == "five_mins_ago":
                _draw_error_popup(canvas, pop_font, 330, 180, "TIME.LOG", "5 MINUTES AGO...")
                _draw_character(
                    canvas, kind="Dude", x=540, y=1310, scale=1.55,
                    squash=(1.0 + pop, 1.0 - pop * 0.5), expression="panic",
                    mouth_open=mouth_val, t=t_sec, font_badge=badge_font,
                )
            else:  # two_machines punchline
                _draw_cheap_time_machine(canvas, tag_font, x=230, y=760, scale=1.05, wobble=math.sin(t_sec * 8) * 5)
                _draw_cheap_time_machine(canvas, tag_font, x=850, y=760, scale=1.05, wobble=-math.sin(t_sec * 8) * 5)
                _draw_character(
                    canvas, kind="Bro", x=330, y=1300, scale=1.34,
                    squash=(1.0 + bounce, 1.0 - bounce * 0.6), expression="smug_ram",
                    mouth_open=mouth_val, t=t_sec, font_badge=badge_font,
                )
                _draw_character(
                    canvas, kind="Dude", x=750, y=1300, scale=1.34,
                    squash=(1.0, 1.0), expression="panic",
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
        "title": "Bro Bought a $1 Time Machine",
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
    print(f"TIME_MACHINE_RESULT={json.dumps(render_time_machine_episode())}")
