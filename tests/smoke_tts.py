"""Real CPU inference smoke test for KokoroTTS."""

from __future__ import annotations

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.tts import KokoroTTS, TTSError  # noqa: E402

SAMPLE_TEXT = (
    "Imagine Earth without the Moon. Ocean tides would shrink to about one third "
    "of their current height, and nights across the planet would become much darker."
)


def main() -> int:
    output_path = PROJECT_ROOT / "outputs" / "audio" / "smoke_kokoro_am_adam.wav"
    tts = KokoroTTS(
        model_id="hexgrad/Kokoro-82M",
        voice="am_adam",
        device="cpu",
        lang_code="a",
        speed=1.0,
    )

    start = time.perf_counter()
    try:
        result = tts.synthesize(SAMPLE_TEXT, output_path)
    except TTSError as exc:
        print(f"[FAIL] TTS smoke test failed: {exc}", file=sys.stderr)
        return 1
    finally:
        tts.release()

    elapsed = time.perf_counter() - start
    print("[OK] Kokoro CPU TTS smoke test succeeded.")
    print(f"Generation time: {elapsed:.2f}s")
    print(f"Audio duration:  {result.duration_seconds:.3f}s")
    print(f"Sample rate:     {result.sample_rate} Hz")
    print(f"Voice:           {result.voice}")
    print(f"Output path:     {result.output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
