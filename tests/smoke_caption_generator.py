"""Smoke test generating captions.ass from existing smoke_moon_fixture transcription."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.subtitles import CaptionError, CaptionStyle, generate_captions  # noqa: E402


def main() -> int:
    manifest_path = (
        PROJECT_ROOT
        / "outputs"
        / "subtitles"
        / "smoke_moon_fixture"
        / "transcription_manifest.json"
    )
    try:
        result = generate_captions(
            manifest_path,
            style=CaptionStyle(),
            output_root=PROJECT_ROOT / "outputs" / "subtitles",
        )
    except CaptionError as exc:
        print(f"[FAIL] Caption generation smoke test failed: {exc}", file=sys.stderr)
        return 1

    print("[OK] ASS caption generation smoke test succeeded.")
    print(f"Script ID:    {result['script_id']}")
    print(f"Event count:  {result['event_count']}")
    print(f"Phrase count: {result['phrase_count']}")
    print(f"Word count:   {result['word_count']}")
    print(f"Output path:  {result['output_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
