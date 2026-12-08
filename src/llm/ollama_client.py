"""Minimal, standard-library client for local Ollama inference."""

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from typing import Any


class OllamaError(Exception):
    """Base exception for Ollama client errors."""


class OllamaConnectionError(OllamaError):
    """Raised when the local Ollama server cannot be reached."""


class OllamaTimeoutError(OllamaError):
    """Raised when an Ollama request exceeds the configured timeout."""


class OllamaResponseError(OllamaError):
    """Raised when Ollama returns an HTTP error or invalid/unexpected payload."""


class OllamaClient:
    """Lightweight HTTP client for a local Ollama instance."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "qwen2.5:3b",
        timeout: float = 180.0,
        keep_alive: int | str = 0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.keep_alive = keep_alive

    def _request(
        self,
        path: str,
        payload: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        effective_timeout = self.timeout if timeout is None else timeout

        data: bytes | None = None
        headers: dict[str, str] = {}
        method = "GET"

        if payload is not None:
            method = "POST"
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"

        req = urllib.request.Request(url, data=data, headers=headers, method=method)

        try:
            with urllib.request.urlopen(req, timeout=effective_timeout) as resp:
                raw_body = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace").strip()
            except OSError:
                pass
            msg = f"Ollama HTTP {exc.code} for {path}"
            if detail:
                msg = f"{msg}: {detail}"
            raise OllamaResponseError(msg) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise OllamaTimeoutError(
                    f"Ollama request to {url} timed out after {effective_timeout}s"
                ) from exc
            raise OllamaConnectionError(
                f"Failed to connect to Ollama at {url}: {exc.reason}"
            ) from exc
        except (TimeoutError, socket.timeout) as exc:
            raise OllamaTimeoutError(
                f"Ollama request to {url} timed out after {effective_timeout}s"
            ) from exc
        except OSError as exc:
            raise OllamaConnectionError(
                f"Network error communicating with Ollama at {url}: {exc}"
            ) from exc

        try:
            parsed = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            raise OllamaResponseError(
                f"Invalid JSON returned by Ollama at {path}: {exc}"
            ) from exc

        if not isinstance(parsed, dict):
            raise OllamaResponseError(
                f"Expected JSON object from Ollama at {path}, got {type(parsed).__name__}"
            )

        return parsed

    def check_connection(self, timeout: float = 5.0) -> list[str]:
        """Verify Ollama connectivity and return available model names."""
        data = self._request("/api/tags", timeout=timeout)
        models = data.get("models")
        if not isinstance(models, list):
            raise OllamaResponseError("Unexpected /api/tags payload: missing 'models' list")

        names: list[str] = []
        for entry in models:
            if isinstance(entry, dict) and isinstance(entry.get("name"), str):
                names.append(entry["name"])
        return names

    def generate_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        *,
        system: str | None = None,
        model: str | None = None,
        options: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Generate a structured JSON response conforming to the given JSON schema."""
        payload: dict[str, Any] = {
            "model": model or self.model,
            "prompt": prompt,
            "stream": False,
            "format": schema,
            "keep_alive": self.keep_alive,
        }
        if system is not None:
            payload["system"] = system
        if options is not None:
            payload["options"] = options

        data = self._request("/api/generate", payload=payload, timeout=timeout)

        raw_response = data.get("response")
        if not isinstance(raw_response, str) or not raw_response.strip():
            raise OllamaResponseError(
                "Ollama /api/generate response missing non-empty 'response' field"
            )

        if data.get("done_reason") == "length":
            raise OllamaResponseError(
                f"Model output truncated (done_reason='length'); raw={raw_response[:300]!r}"
            )

        try:
            structured = json.loads(raw_response)
        except json.JSONDecodeError as exc:
            raise OllamaResponseError(
                f"Model output is not valid JSON: {exc}; raw={raw_response[:300]!r}"
            ) from exc

        if not isinstance(structured, dict):
            raise OllamaResponseError(
                f"Expected JSON object in model output, got {type(structured).__name__}"
            )

        return structured
