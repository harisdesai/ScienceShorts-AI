"""Smoke test for ScriptGenerator using verified facts about the Moon disappearing."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.llm.ollama_client import OllamaClient, OllamaError  # noqa: E402
from src.scripts.generator import ScriptGenerator, ScriptValidationError  # noqa: E402

TOPIC = "What If the Moon Suddenly Disappeared?"

VERIFIED_FACTS = [
    "The Moon's gravity drives most of Earth's ocean tides; without it, tides would shrink to about one-third of their current height, driven mainly by the Sun.",
    "Nights on Earth would become much darker because the Moon reflects sunlight onto Earth's surface.",
    "Many nocturnal animals and marine species rely on moonlight and tidal cycles for navigation, feeding, and reproduction.",
    "Over millions of years, the Moon stabilizes Earth's axial tilt near 23.5 degrees; without it, Earth's tilt could wobble dramatically over long timescales.",
    "Large long-term shifts in axial tilt would trigger extreme, unpredictable changes in Earth's seasons and climate.",
    "Tidal friction from the Moon gradually slows Earth's rotation, so without the Moon, Earth's day length would stop lengthening.",
]


def main() -> int:
    client = OllamaClient(
        base_url="http://127.0.0.1:11434",
        model="qwen2.5:3b",
        timeout=180.0,
        keep_alive=0,
    )
    generator = ScriptGenerator(client=client, output_dir=PROJECT_ROOT / "outputs" / "scripts")

    try:
        script, validation, saved_path = generator.generate(
            topic=TOPIC,
            facts=VERIFIED_FACTS,
            save=True,
        )
    except ScriptValidationError as exc:
        print(f"[FAIL] Script validation failed: {exc}", file=sys.stderr)
        if exc.raw_response is not None:
            print("Raw model response:", file=sys.stderr)
            print(json.dumps(exc.raw_response, indent=2, ensure_ascii=False), file=sys.stderr)
        return 1
    except (OllamaError, ValueError) as exc:
        print(f"[FAIL] Script generation failed: {exc}", file=sys.stderr)
        return 1

    print("[OK] Script generation and validation succeeded.")
    print(f"Saved file: {saved_path}")
    print("Validation summary:")
    print(json.dumps(validation, indent=2))
    print("Generated script JSON:")
    print(json.dumps(script, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
