"""Procedural cinematic ambient audio and sound effects synthesis."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

SUPPORTED_SFX_TYPES: tuple[str, ...] = (
    "impact",
    "rumble",
    "whoosh",
    "riser",
    "bass_swell",
)


class SoundDesignError(Exception):
    """Raised when SFX manifest validation or procedural synthesis fails."""


def _moving_average_lowpass(signal: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return signal
    kernel = np.ones(window, dtype=np.float32) / float(window)
    return np.convolve(signal, kernel, mode="same").astype(np.float32)


def generate_ambient_bed(
    duration: float,
    *,
    sample_rate: int = 44100,
    seed: int = 42,
    fade_in: float = 1.5,
    fade_out: float = 2.5,
) -> np.ndarray:
    """Synthesize a warm, evolving stereo cinematic ambient pad without harsh tones."""
    if duration <= 0:
        raise SoundDesignError(f"Ambient duration must be positive, got {duration}")

    n_samples = max(1, int(round(duration * sample_rate)))
    t = np.linspace(0.0, duration, n_samples, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)

    # Warm sub-harmonic & fifth pad (A1=55Hz, E2=82.41Hz, A2=110Hz) with slow LFO breathing
    lfo1 = 0.65 + 0.35 * np.sin(2.0 * np.pi * 0.09 * t)
    lfo2 = 0.65 + 0.35 * np.sin(2.0 * np.pi * 0.13 * t + 1.2)
    pad_l = (
        0.45 * np.sin(2.0 * np.pi * 55.0 * t) * lfo1
        + 0.30 * np.sin(2.0 * np.pi * 82.41 * t + 0.3) * lfo2
        + 0.18 * np.sin(2.0 * np.pi * 110.0 * t + 0.7) * lfo1
    )
    pad_r = (
        0.45 * np.sin(2.0 * np.pi * 55.15 * t + 0.2) * lfo2
        + 0.30 * np.sin(2.0 * np.pi * 82.25 * t + 0.9) * lfo1
        + 0.18 * np.sin(2.0 * np.pi * 110.2 * t + 1.1) * lfo2
    )

    # Filtered atmospheric air texture
    noise_l = _moving_average_lowpass(rng.normal(0.0, 0.25, n_samples).astype(np.float32), 65)
    noise_r = _moving_average_lowpass(rng.normal(0.0, 0.25, n_samples).astype(np.float32), 65)

    stereo = np.stack([pad_l + 0.35 * noise_l, pad_r + 0.35 * noise_r], axis=1).astype(np.float32)

    # Smooth fade-in and calm fade-out
    fi_samples = min(n_samples // 2, int(round(fade_in * sample_rate)))
    fo_samples = min(n_samples // 2, int(round(fade_out * sample_rate)))
    if fi_samples > 0:
        stereo[:fi_samples] *= np.linspace(0.0, 1.0, fi_samples, dtype=np.float32)[:, None]
    if fo_samples > 0:
        stereo[-fo_samples:] *= np.linspace(1.0, 0.0, fo_samples, dtype=np.float32)[:, None]

    peak = float(np.max(np.abs(stereo)))
    if peak > 0:
        stereo = stereo * (0.60 / peak)
    return stereo


def synthesize_sfx(
    sfx_type: str,
    duration: float,
    *,
    sample_rate: int = 44100,
    seed: int = 0,
) -> np.ndarray:
    """Synthesize a single stereo cinematic sound effect."""
    if sfx_type not in SUPPORTED_SFX_TYPES:
        raise SoundDesignError(
            f"Unsupported sfx_type {sfx_type!r}; expected one of {SUPPORTED_SFX_TYPES}"
        )
    if duration <= 0:
        raise SoundDesignError(f"SFX duration must be positive, got {duration}")

    n_samples = max(1, int(round(duration * sample_rate)))
    t = np.linspace(0.0, duration, n_samples, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)

    if sfx_type == "impact":
        freq = 34.0 + 56.0 * np.exp(-t * 5.0)
        phase = 2.0 * np.pi * np.cumsum(freq) / sample_rate
        sub = np.sin(phase) * np.exp(-t * 2.4)
        burst = _moving_average_lowpass(rng.normal(0.0, 1.0, n_samples).astype(np.float32), 28)
        burst *= np.exp(-t * 6.0)
        mono = 0.75 * sub + 0.35 * burst
    elif sfx_type == "rumble":
        raw_noise = rng.normal(0.0, 1.0, n_samples).astype(np.float32)
        low_noise = _moving_average_lowpass(_moving_average_lowpass(raw_noise, 95), 95)
        sub_mod = 0.6 + 0.4 * np.sin(2.0 * np.pi * 0.8 * t)
        sub_tone = 0.35 * np.sin(2.0 * np.pi * 42.0 * t)
        env = np.sin(np.pi * np.clip(t / duration, 0.0, 1.0)) ** 0.7
        mono = (low_noise * 1.8 * sub_mod + sub_tone) * env
    elif sfx_type == "whoosh":
        raw_noise = rng.normal(0.0, 1.0, n_samples).astype(np.float32)
        smooth_noise = _moving_average_lowpass(raw_noise, 24)
        env = np.sin(np.pi * np.clip(t / duration, 0.0, 1.0)) ** 1.6
        mono = smooth_noise * env
    elif sfx_type == "riser":
        norm_t = np.clip(t / duration, 0.0, 1.0)
        freq = 45.0 + 95.0 * (norm_t ** 1.8)
        phase = 2.0 * np.pi * np.cumsum(freq) / sample_rate
        sweep_air = _moving_average_lowpass(rng.normal(0.0, 1.0, n_samples).astype(np.float32), 22)
        env = (norm_t ** 1.8) * (1.0 - np.maximum(0.0, (norm_t - 0.88) / 0.12))
        mono = (0.55 * np.sin(phase) + 0.45 * sweep_air) * env
    else:  # bass_swell
        norm_t = np.clip(t / duration, 0.0, 1.0)
        env = np.sin(np.pi * norm_t) ** 1.2
        mono = (0.7 * np.sin(2.0 * np.pi * 55.0 * t) + 0.3 * np.sin(2.0 * np.pi * 110.0 * t)) * env

    mono = mono.astype(np.float32)
    peak = float(np.max(np.abs(mono)))
    if peak > 0:
        mono = mono / peak * 0.75

    # Subtle stereo micro-offset for spaciousness
    delay = min(n_samples - 1, max(1, int(0.004 * sample_rate)))
    right = np.concatenate([np.zeros(delay, dtype=np.float32), mono[:-delay]])
    return np.stack([mono, right], axis=1).astype(np.float32)


def validate_sfx_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    """Validate audio effects manifest structure and bounds."""
    if not isinstance(manifest, dict):
        raise SoundDesignError("SFX manifest must be a JSON object")

    effects = manifest.get("effects", [])
    if not isinstance(effects, list):
        raise SoundDesignError("'effects' must be a list")

    for idx, eff in enumerate(effects, start=1):
        if not isinstance(eff, dict):
            raise SoundDesignError(f"Effect {idx} must be an object")
        sfx_type = eff.get("sfx_type")
        if sfx_type not in SUPPORTED_SFX_TYPES:
            raise SoundDesignError(
                f"Effect {idx} has unsupported sfx_type {sfx_type!r}; expected {SUPPORTED_SFX_TYPES}"
            )
        ts = float(eff.get("timestamp", -1.0))
        dur = float(eff.get("duration", 0.0))
        vol = float(eff.get("volume", 0.3))
        if ts < 0.0:
            raise SoundDesignError(f"Effect {idx} timestamp must be >= 0, got {ts}")
        if dur <= 0.0:
            raise SoundDesignError(f"Effect {idx} duration must be > 0, got {dur}")
        if not (0.0 <= vol <= 1.0):
            raise SoundDesignError(f"Effect {idx} volume must be in [0.0, 1.0], got {vol}")

    return manifest


def save_sfx_manifest(manifest: dict[str, Any], output_path: Path | str) -> Path:
    """Validate and atomically save sfx_manifest.json."""
    validate_sfx_manifest(manifest)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".staging_sfx_") as tmp:
        staged = Path(tmp) / target.name
        staged.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        shutil.move(str(staged), str(target))
    return target


def render_soundtrack_bed(
    sfx_manifest_path: Path | str,
    output_wav_path: Path | str,
    *,
    total_duration: float,
    sample_rate: int = 44100,
) -> Path | None:
    """Render procedural ambient bed + enabled SFX from sfx_manifest.json to a stereo WAV."""
    if total_duration <= 0:
        raise SoundDesignError(f"total_duration must be positive, got {total_duration}")

    m_path = Path(sfx_manifest_path)
    if not m_path.exists():
        raise SoundDesignError(f"SFX manifest not found: {m_path}")
    try:
        manifest = json.loads(m_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SoundDesignError(f"Failed to parse SFX manifest {m_path}: {exc}") from exc

    validate_sfx_manifest(manifest)

    enable_music = bool(manifest.get("enable_music", True))
    enable_sfx = bool(manifest.get("enable_sfx", True))
    ambient_cfg = manifest.get("ambient") or {}
    ambient_enabled = enable_music and bool(ambient_cfg.get("enabled", True))

    n_samples = max(1, int(round(total_duration * sample_rate)))
    mix = np.zeros((n_samples, 2), dtype=np.float32)
    has_audio = False

    if ambient_enabled:
        bed = generate_ambient_bed(
            total_duration,
            sample_rate=sample_rate,
            seed=int(ambient_cfg.get("seed", 42)),
            fade_in=float(ambient_cfg.get("fade_in", 1.5)),
            fade_out=float(ambient_cfg.get("fade_out", 2.5)),
        )
        amb_vol = float(ambient_cfg.get("volume", 1.0))
        mix[: bed.shape[0]] += bed[:n_samples] * amb_vol
        has_audio = True

    if enable_sfx:
        for idx, eff in enumerate(manifest.get("effects", [])):
            if not bool(eff.get("enabled", True)):
                continue
            ts = float(eff["timestamp"])
            dur = float(eff["duration"])
            vol = float(eff.get("volume", 0.3))
            if vol <= 0.0 or ts >= total_duration:
                continue

            sfx_audio = synthesize_sfx(
                eff["sfx_type"],
                dur,
                sample_rate=sample_rate,
                seed=int(eff.get("seed", idx + 1)),
            )
            start_idx = int(round(ts * sample_rate))
            end_idx = min(n_samples, start_idx + sfx_audio.shape[0])
            copy_len = end_idx - start_idx
            if copy_len > 0:
                mix[start_idx:end_idx] += sfx_audio[:copy_len] * vol
                has_audio = True

    if not has_audio:
        return None

    # Soft peak limiting to prevent clipping
    peak = float(np.max(np.abs(mix)))
    if peak > 0.88:
        mix = np.tanh(mix / peak * 1.2) * 0.85

    out_path = Path(output_wav_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), mix, sample_rate, subtype="PCM_16")
    return out_path
