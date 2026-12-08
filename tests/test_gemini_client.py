"""Focused mocked unit tests for src/llm/gemini_client.py (no live API calls)."""

from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.llm.gemini_client import (  # noqa: E402
    DEFAULT_MODEL,
    SECONDARY_MODEL,
    GeminiAuthError,
    GeminiClient,
    GeminiError,
    GeminiRateLimitError,
    GeminiResponseError,
    load_gemini_api_key,
)


def _fake_response(
    text: str,
    *,
    prompt_tokens: int = 12,
    completion_tokens: int = 24,
    total_tokens: int = 36,
) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        text=text,
        usage_metadata=types.SimpleNamespace(
            prompt_token_count=prompt_tokens,
            candidates_token_count=completion_tokens,
            total_token_count=total_tokens,
        ),
    )


class _StatusError(Exception):
    def __init__(self, message: str, code: int) -> None:
        super().__init__(message)
        self.code = code


class TestGeminiClient(unittest.TestCase):
    def test_defaults_and_key_loading_priority_without_exposure(self) -> None:
        self.assertEqual(DEFAULT_MODEL, "gemini-3.6-flash")
        self.assertEqual(SECONDARY_MODEL, "gemini-3.5-flash-lite")

        with tempfile.TemporaryDirectory() as tmp:
            key_file = Path(tmp) / "gemini_api_key.txt"
            key_file.write_text("AIzaFileKey12345678901234567890\n", encoding="utf-8")
            with patch.dict(os.environ, {"GEMINI_API_KEY": "AIzaEnvKey12345678901234567890"}):
                self.assertEqual(
                    load_gemini_api_key(api_key_path=key_file),
                    "AIzaFileKey12345678901234567890",
                )

            missing_file = Path(tmp) / "missing.txt"
            with patch.dict(os.environ, {"GEMINI_API_KEY": "AIzaEnvKey12345678901234567890"}):
                self.assertEqual(
                    load_gemini_api_key(api_key_path=missing_file),
                    "AIzaEnvKey12345678901234567890",
                )

            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(GeminiAuthError):
                    load_gemini_api_key(api_key_path=missing_file)

    def test_sdk_client_disables_sdk_retries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            key_file = Path(tmp) / "gemini_api_key.txt"
            key_file.write_text("AIzaTestKey12345678901234567890", encoding="utf-8")

            with patch("google.genai.Client") as mock_sdk_ctor:
                client = GeminiClient(api_key_path=key_file)
                client._get_client()

            mock_sdk_ctor.assert_called_once()
            kwargs = mock_sdk_ctor.call_args.kwargs
            self.assertEqual(kwargs["api_key"], "AIzaTestKey12345678901234567890")
            self.assertEqual(kwargs["http_options"].retry_options.attempts, 1)

    def test_generate_text_and_structured_json_without_tools(self) -> None:
        mock_sdk = MagicMock()
        mock_sdk.models.generate_content.side_effect = [
            _fake_response("Hello science!", prompt_tokens=10, completion_tokens=5, total_tokens=15),
            _fake_response('{"title": "Neutron Stars"}', prompt_tokens=20, completion_tokens=10, total_tokens=30),
        ]

        client = GeminiClient(client=mock_sdk)
        res_text = client.generate_text("Explain gravity.", system="Be concise.")
        self.assertEqual(res_text.model, DEFAULT_MODEL)
        self.assertEqual(res_text.content, "Hello science!")
        self.assertEqual(res_text.usage.total_tokens, 15)
        self.assertGreaterEqual(res_text.duration_seconds, 0.0)
        cfg1 = mock_sdk.models.generate_content.call_args_list[0].kwargs["config"]
        self.assertIsNone(cfg1.tools)

        schema = {"type": "object", "properties": {"title": {"type": "string"}}, "required": ["title"]}
        res_json = client.generate_json("Return JSON.", schema)
        self.assertEqual(res_json.parsed_json, {"title": "Neutron Stars"})
        cfg2 = mock_sdk.models.generate_content.call_args_list[1].kwargs["config"]
        self.assertEqual(cfg2.response_mime_type, "application/json")
        self.assertEqual(cfg2.response_json_schema, schema)
        self.assertIsNone(cfg2.tools)

    def test_503_retries_with_backoff_then_falls_back_to_secondary_model(self) -> None:
        mock_sdk = MagicMock()
        mock_sdk.models.generate_content.side_effect = [
            _StatusError("503 UNAVAILABLE", 503),
            _StatusError("503 UNAVAILABLE", 503),
            _StatusError("503 UNAVAILABLE", 503),
            _fake_response("Fallback response"),
        ]
        sleeps: list[float] = []
        client = GeminiClient(
            client=mock_sdk,
            max_503_retries=2,
            base_backoff_seconds=1.0,
            max_backoff_seconds=5.0,
            sleep_fn=sleeps.append,
        )
        res = client.generate_text("Test 503 fallback")
        self.assertEqual(res.model, SECONDARY_MODEL)
        self.assertEqual(res.content, "Fallback response")
        self.assertEqual(sleeps, [1.0, 2.0])
        called_models = [c.kwargs["model"] for c in mock_sdk.models.generate_content.call_args_list]
        self.assertEqual(
            called_models,
            [DEFAULT_MODEL, DEFAULT_MODEL, DEFAULT_MODEL, SECONDARY_MODEL],
        )

    def test_429_and_unavailable_model_fallback_without_503_retry(self) -> None:
        mock_sdk = MagicMock()
        mock_sdk.models.generate_content.side_effect = [
            _StatusError("429 RESOURCE_EXHAUSTED", 429),
            _fake_response("Lite ok"),
        ]
        sleeps: list[float] = []
        client = GeminiClient(client=mock_sdk, sleep_fn=sleeps.append)
        res = client.generate_text("Test 429")
        self.assertEqual(res.model, SECONDARY_MODEL)
        self.assertEqual(sleeps, [])

        # Both models 429 -> GeminiRateLimitError
        mock_sdk.models.generate_content.side_effect = [
            _StatusError("429 RESOURCE_EXHAUSTED", 429),
            _StatusError("429 RESOURCE_EXHAUSTED", 429),
        ]
        with self.assertRaises(GeminiRateLimitError):
            client.generate_text("Test 429 exhausted")

        # 404 model unavailable falls back
        mock_sdk.models.generate_content.side_effect = [
            _StatusError("404 Model not found", 404),
            _fake_response("Secondary ok"),
        ]
        res2 = client.generate_text("Test 404")
        self.assertEqual(res2.model, SECONDARY_MODEL)

    def test_invalid_credentials_never_retry_and_redact_keys(self) -> None:
        mock_sdk = MagicMock()
        mock_sdk.models.generate_content.side_effect = _StatusError(
            "401 API_KEY_INVALID AIzaSecretKey12345678901234567890", 401
        )
        sleeps: list[float] = []
        client = GeminiClient(client=mock_sdk, sleep_fn=sleeps.append)
        with self.assertRaises(GeminiAuthError) as ctx:
            client.generate_text("Test auth error")
        self.assertEqual(mock_sdk.models.generate_content.call_count, 1)
        self.assertEqual(sleeps, [])
        self.assertNotIn("AIzaSecretKey12345678901234567890", str(ctx.exception))

    def test_request_budget_cap_and_invalid_json_error(self) -> None:
        mock_sdk = MagicMock()
        mock_sdk.models.generate_content.side_effect = _StatusError("503", 503)
        client = GeminiClient(
            client=mock_sdk,
            max_503_retries=5,
            max_total_requests=2,
            sleep_fn=lambda _d: None,
        )
        with self.assertRaises(GeminiError):
            client.generate_text("Test budget")
        self.assertEqual(mock_sdk.models.generate_content.call_count, 2)

        mock_sdk.models.generate_content.side_effect = [_fake_response("{not json")]
        with self.assertRaises(GeminiResponseError):
            client.generate_json("Bad JSON", {"type": "object"})


if __name__ == "__main__":
    unittest.main()
