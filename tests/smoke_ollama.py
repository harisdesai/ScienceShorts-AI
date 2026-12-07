"""Smoke test for local Ollama connectivity and structured JSON generation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.llm.ollama_client import OllamaClient, OllamaError  # noqa: E402

SMOKE_SCHEMA = {
    "type": "object",
    "properties": {
        "topic": {"type": "string"},
        "fact": {"type": "string"},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
    },
    "required": ["topic", "fact", "confidence"],
    "additionalProperties": False,
}


def main() -> int:
    client = OllamaClient(
        base_url="http://127.0.0.1:11434",
        model="qwen2.5:3b",
        timeout=120.0,
        keep_alive=0,
    )

    try:
        models = client.check_connection()
    except OllamaError as exc:
        print(f"[FAIL] Connectivity check failed: {exc}", file=sys.stderr)
        return 1

    print(f"[OK] Connected to Ollama at {client.base_url}")
    print(f"     Available models: {models}")

    if not any(m == client.model or m.startswith(f"{client.model}:") for m in models):
        print(
            f"[WARN] Model '{client.model}' not listed in /api/tags; attempting generation anyway."
        )

    try:
        result = client.generate_json(
            prompt="Give one brief, verified scientific fact about water.",
            schema=SMOKE_SCHEMA,
            system="Respond strictly with JSON matching the requested schema.",
            options={"temperature": 0.2},
        )
    except OllamaError as exc:
        print(f"[FAIL] Structured generation failed: {exc}", file=sys.stderr)
        return 1

    missing = [key for key in ("topic", "fact", "confidence") if key not in result]
    if missing:
        print(f"[FAIL] Missing expected keys in JSON output: {missing}", file=sys.stderr)
        return 1

    if not all(isinstance(result[k], str) and result[k].strip() for k in ("topic", "fact")):
        print(f"[FAIL] Expected non-empty strings for 'topic' and 'fact': {result}", file=sys.stderr)
        return 1

    if result["confidence"] not in ("high", "medium", "low"):
        print(f"[FAIL] Unexpected 'confidence' value: {result['confidence']!r}", file=sys.stderr)
        return 1

    print("[OK] Structured JSON generation succeeded (keep_alive=0):")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
