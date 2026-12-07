"""Real FFmpeg smoke test mixing synthetic background music and normalizing loudness."""

from __future__ import annotations

import math
import struct
import sys
import tempfile
import wave
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio import AudioMixConfig, AudioMixError, AudioMixer  # noqa: E402


def _write_synthetic_ambient_wav(path: Path, duration_s: float = 10.0, sample_rate: int = 44100) -> None:
    """Generate a temporary synthetic ambient chord WAV for testing only."""
    n_samples = int(duration_s * sample_rate)
    freqs = (220.0, 277.18, 329.63)  # A major triad
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            t = i / sample_rate
            val = sum(math.sin(2.0 * math.pi * f * t) for f in freqs) / len(freqs)
            sample = max(-32767, min(32767, int(val * 0.4 * 32767)))
            frames.extend(struct.pack("<hh", sample, sample))
        wf.writeframes(bytes(frames))


def main() -> int:
    input_video = (
        PROJECT_ROOT
        / "outputs"
        / "videos"
        / "smoke_moon_fixture"
        / "smoke_moon_fixture_captioned.mp4"
    )
    output_video = (
        PROJECT_ROOT
        / "outputs"
        / "videos"
        / "smoke_moon_fixture"
        / "smoke_moon_fixture_final.mp4"
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        synth_music = Path(tmpdir) / "synthetic_ambient.wav"
        _write_synthetic_ambient_wav(synth_music, duration_s=10.0)

        mixer = AudioMixer(config=AudioMixConfig(music_volume=0.12))
        try:
            result = mixer.mix(
                input_video,
                output_video,
                music_path=synth_music,
            )
        except AudioMixError as exc:
            print(f"[FAIL] Audio mixer smoke test failed: {exc}", file=sys.stderr)
            return 1

    print("[OK] Audio mixing and loudness normalization smoke test succeeded.")
    print(f"Processing time:     {result.processing_time:.3f}s")
    print(f"Integrated loudness: {result.integrated_lufs:.2f} LUFS")
    print(f"True peak:           {result.true_peak_dbtp:.2f} dBTP")
    print(f"Duration:            {result.duration:.3f}s (drift {result.duration_drift:.3f}s)")
    print(f"Music applied:       {result.music_applied}")
    print(f"Output path:         {result.output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
