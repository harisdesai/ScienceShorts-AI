"""Modular Google Gemini client using google-genai with bounded retries and fallback."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from src.llm.gemini_usage import GeminiQuotaBlockedError, GeminiUsageError, GeminiUsageStore

DEFAULT_MODEL = "gemini-3.6-flash"
SECONDARY_MODEL = "gemini-3.5-flash-lite"
DEFAULT_API_KEY_PATH = Path("credentials") / "gemini_api_key.txt"
DEFAULT_ESTIMATED_OUTPUT_TOKENS = 1024


class GeminiError(Exception):
    """Base exception for Gemini client errors."""


class GeminiAuthError(GeminiError):
    """Raised when Gemini API credentials are missing or invalid."""


class GeminiRateLimitError(GeminiError):
    """Raised when Gemini quota/rate limits are exhausted across fallback models."""


class GeminiResponseError(GeminiError):
    """Raised when Gemini returns an invalid, empty, or unexpected response."""


@dataclass(frozen=True)
class GeminiTokenUsage:
    """Token usage reported by Gemini generate_content responses."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    thinking_tokens: int = 0
    raw_prompt_tokens: int | None = None
    raw_completion_tokens: int | None = None
    raw_thinking_tokens: int | None = None
    raw_total_tokens: int | None = None


@dataclass(frozen=True)
class GeminiResult:
    """Structured result returned by GeminiClient text and JSON generation."""

    model: str
    content: str
    usage: GeminiTokenUsage
    duration_seconds: float
    parsed_json: dict[str, Any] | None = None


def _redact_secrets(message: str, api_key: str = "") -> str:
    cleaned = message
    if api_key:
        cleaned = cleaned.replace(api_key, "[REDACTED]")
    cleaned = re.sub(r"AIza[0-9A-Za-z\-_]{20,}", "[REDACTED]", cleaned)
    return cleaned


def load_gemini_api_key(
    *,
    api_key: str | None = None,
    api_key_path: Path | str = DEFAULT_API_KEY_PATH,
) -> str:
    """Load Gemini API key from explicit arg, credentials file, or GEMINI_API_KEY env var."""
    if api_key and api_key.strip():
        return api_key.strip()

    key_file = Path(api_key_path)
    if key_file.exists() and key_file.is_file():
        try:
            file_key = key_file.read_text(encoding="utf-8").strip()
            if file_key:
                return file_key
        except OSError as exc:
            raise GeminiAuthError(f"Failed to read Gemini API key file: {exc}") from exc

    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key

    raise GeminiAuthError(
        f"Gemini API key not found in '{key_file}' or GEMINI_API_KEY environment variable."
    )


def _extract_status_code(exc: Exception) -> int | None:
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    resp = getattr(exc, "response", None)
    if resp is not None:
        status = getattr(resp, "status_code", None) or getattr(resp, "status", None)
        if isinstance(status, int):
            return status
    match = re.search(r"\b(400|401|403|404|429|500|502|503|504)\b", str(exc))
    return int(match.group(1)) if match else None


def _is_auth_error(exc: Exception, status_code: int | None) -> bool:
    if status_code in (401, 403):
        return True
    msg = str(exc).upper()
    return any(
        marker in msg
        for marker in ("API_KEY_INVALID", "INVALID_ARGUMENT: API KEY", "PERMISSION_DENIED", "UNAUTHENTICATED")
    )


def _is_unavailable_model_error(exc: Exception, status_code: int | None) -> bool:
    if status_code == 404:
        return True
    msg = str(exc).lower()
    return "not found" in msg or "is not supported for generatecontent" in msg


def estimate_request_tokens(
    prompt: str,
    *,
    system: str | None = None,
    schema: dict[str, Any] | None = None,
    max_output_tokens: int | None = None,
) -> int:
    """Conservatively estimate total request tokens (inputs + output budget) locally."""
    schema_text = json.dumps(schema, sort_keys=True) if schema is not None else ""
    total_chars = len(prompt) + len(system or "") + len(schema_text)
    input_tokens = max(1, (total_chars + 2) // 3) + 32
    output_budget = (
        max(1, int(max_output_tokens))
        if max_output_tokens is not None
        else DEFAULT_ESTIMATED_OUTPUT_TOKENS
    )
    return input_tokens + output_budget


def _extract_usage(response: Any) -> GeminiTokenUsage:
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return GeminiTokenUsage()

    raw_p = getattr(meta, "prompt_token_count", None)
    raw_c = getattr(meta, "candidates_token_count", None)
    raw_th = getattr(meta, "thoughts_token_count", None)
    raw_t = getattr(meta, "total_token_count", None)

    p_opt = int(raw_p) if raw_p is not None else None
    c_opt = int(raw_c) if raw_c is not None else None
    th_opt = int(raw_th) if raw_th is not None else None
    if raw_t is not None:
        t_opt: int | None = int(raw_t)
    elif p_opt is not None and c_opt is not None:
        t_opt = p_opt + c_opt + (th_opt or 0)
    else:
        t_opt = None

    return GeminiTokenUsage(
        prompt_tokens=p_opt or 0,
        completion_tokens=c_opt or 0,
        total_tokens=t_opt or 0,
        thinking_tokens=th_opt or 0,
        raw_prompt_tokens=p_opt,
        raw_completion_tokens=c_opt,
        raw_thinking_tokens=th_opt,
        raw_total_tokens=t_opt,
    )


class GeminiClient:
    """Modular Gemini client with bounded 503 retries and 429/503/404 model fallback."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        api_key_path: Path | str = DEFAULT_API_KEY_PATH,
        primary_model: str = DEFAULT_MODEL,
        secondary_model: str | None = SECONDARY_MODEL,
        max_503_retries: int = 2,
        base_backoff_seconds: float = 1.0,
        max_backoff_seconds: float = 8.0,
        max_total_requests: int = 6,
        sleep_fn: Callable[[float], None] = time.sleep,
        client: Any | None = None,
        usage_tracker: GeminiUsageStore | None = None,
        feature: str = "",
        job_id: str = "",
    ) -> None:
        self._explicit_api_key = api_key
        self.api_key_path = Path(api_key_path)
        self.primary_model = primary_model
        self.secondary_model = secondary_model
        self.max_503_retries = max(0, int(max_503_retries))
        self.base_backoff_seconds = max(0.0, float(base_backoff_seconds))
        self.max_backoff_seconds = max(0.0, float(max_backoff_seconds))
        self.max_total_requests = max(1, int(max_total_requests))
        self._sleep = sleep_fn
        self._client = client
        self._resolved_key: str = ""
        self.usage_tracker = usage_tracker
        self.feature = feature
        self.job_id = job_id

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client

        self._resolved_key = load_gemini_api_key(
            api_key=self._explicit_api_key,
            api_key_path=self.api_key_path,
        )
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise GeminiError("google-genai SDK is not installed.") from exc

        http_options = types.HttpOptions(
            retry_options=types.HttpRetryOptions(attempts=1),
        )
        self._client = genai.Client(
            api_key=self._resolved_key,
            http_options=http_options,
        )
        return self._client

    def _build_config(
        self,
        *,
        system: str | None,
        temperature: float,
        max_output_tokens: int | None,
        schema: dict[str, Any] | None,
    ) -> Any:
        from google.genai import types

        kwargs: dict[str, Any] = {
            "temperature": float(temperature),
        }
        if system is not None:
            kwargs["system_instruction"] = system
        if max_output_tokens is not None:
            kwargs["max_output_tokens"] = int(max_output_tokens)
        if schema is not None:
            kwargs["response_mime_type"] = "application/json"
            kwargs["response_json_schema"] = schema
        # Never set tools / Google Search grounding or paid features.
        return types.GenerateContentConfig(**kwargs)

    def _model_candidates(self, model: str | None) -> list[str]:
        first = (model or self.primary_model).strip()
        candidates = [first]
        if self.secondary_model and self.secondary_model.strip() and self.secondary_model.strip() != first:
            candidates.append(self.secondary_model.strip())
        return candidates

    def _generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        model: str | None = None,
        temperature: float = 0.4,
        max_output_tokens: int | None = None,
        schema: dict[str, Any] | None = None,
        feature: str | None = None,
        job_id: str | None = None,
    ) -> GeminiResult:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")

        eff_feature = self.feature if feature is None else feature
        eff_job_id = self.job_id if job_id is None else job_id
        sdk_client = self._get_client()
        config = self._build_config(
            system=system,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            schema=schema,
        )
        candidates = self._model_candidates(model)
        est_tokens = (
            estimate_request_tokens(
                prompt,
                system=system,
                schema=schema,
                max_output_tokens=max_output_tokens,
            )
            if self.usage_tracker is not None
            else None
        )
        total_requests = 0
        last_error: Exception | None = None

        for target_model in candidates:
            retries_503 = 0
            while True:
                if total_requests >= self.max_total_requests:
                    raise GeminiError(
                        f"Exceeded maximum Gemini request budget ({self.max_total_requests})."
                    ) from last_error

                total_requests += 1
                attempt_id: int | None = None
                if self.usage_tracker is not None:
                    try:
                        attempt_id = self.usage_tracker.reserve_attempt(
                            model=target_model,
                            feature=eff_feature,
                            job_id=eff_job_id,
                            attempt_number=total_requests,
                            estimated_tokens=est_tokens,
                        )
                    except GeminiQuotaBlockedError as exc:
                        last_error = exc
                        break
                    except GeminiUsageError:
                        raise

                start_t = time.perf_counter()
                try:
                    response = sdk_client.models.generate_content(
                        model=target_model,
                        contents=prompt,
                        config=config,
                    )
                    duration = round(time.perf_counter() - start_t, 3)
                    text = str(getattr(response, "text", None) or "").strip()
                    if not text:
                        raise GeminiResponseError(
                            f"Gemini model '{target_model}' returned an empty response."
                        )

                    parsed_json: dict[str, Any] | None = None
                    if schema is not None:
                        try:
                            parsed = json.loads(text)
                        except json.JSONDecodeError as exc:
                            raise GeminiResponseError(
                                f"Gemini model '{target_model}' returned invalid JSON: {exc}; raw={text[:300]!r}"
                            ) from exc
                        if not isinstance(parsed, dict):
                            raise GeminiResponseError(
                                f"Expected JSON object from '{target_model}', got {type(parsed).__name__}"
                            )
                        parsed_json = parsed

                    usage = _extract_usage(response)
                    if self.usage_tracker is not None and attempt_id is not None:
                        self.usage_tracker.finalize_attempt(
                            attempt_id,
                            status="success",
                            http_status=200,
                            latency_ms=duration * 1000.0,
                            prompt_tokens=usage.raw_prompt_tokens,
                            completion_tokens=usage.raw_completion_tokens,
                            thinking_tokens=usage.raw_thinking_tokens,
                            total_tokens=usage.raw_total_tokens,
                        )

                    return GeminiResult(
                        model=target_model,
                        content=text,
                        usage=usage,
                        duration_seconds=duration,
                        parsed_json=parsed_json,
                    )
                except GeminiUsageError:
                    raise
                except GeminiResponseError:
                    duration = round(time.perf_counter() - start_t, 3)
                    if self.usage_tracker is not None and attempt_id is not None:
                        self.usage_tracker.finalize_attempt(
                            attempt_id,
                            status="invalid_response",
                            http_status=200,
                            latency_ms=duration * 1000.0,
                            error_category="invalid_response",
                        )
                    raise
                except Exception as exc:
                    duration = round(time.perf_counter() - start_t, 3)
                    last_error = exc
                    status_code = _extract_status_code(exc)
                    safe_msg = _redact_secrets(str(exc), self._resolved_key)

                    if _is_auth_error(exc, status_code):
                        if self.usage_tracker is not None and attempt_id is not None:
                            self.usage_tracker.finalize_attempt(
                                attempt_id,
                                status="auth_error",
                                http_status=status_code,
                                latency_ms=duration * 1000.0,
                                error_category="auth_error",
                            )
                        raise GeminiAuthError(
                            f"Gemini authentication failed (never retrying): {safe_msg}"
                        ) from exc

                    if status_code == 503 and retries_503 < self.max_503_retries:
                        if self.usage_tracker is not None and attempt_id is not None:
                            self.usage_tracker.finalize_attempt(
                                attempt_id,
                                status="retry_503",
                                http_status=status_code,
                                latency_ms=duration * 1000.0,
                                error_category="server_unavailable_503",
                            )
                        delay = min(
                            self.base_backoff_seconds * (2**retries_503),
                            self.max_backoff_seconds,
                        )
                        retries_503 += 1
                        self._sleep(delay)
                        continue

                    if (
                        status_code in (429, 503)
                        or _is_unavailable_model_error(exc, status_code)
                    ):
                        if self.usage_tracker is not None and attempt_id is not None:
                            err_status = "rate_limited" if status_code == 429 else "error"
                            self.usage_tracker.finalize_attempt(
                                attempt_id,
                                status=err_status,
                                http_status=status_code,
                                latency_ms=duration * 1000.0,
                                error_category=f"http_{status_code or 'unavailable'}",
                            )
                        # Fall back to secondary model if one remains.
                        break

                    if self.usage_tracker is not None and attempt_id is not None:
                        self.usage_tracker.finalize_attempt(
                            attempt_id,
                            status="error",
                            http_status=status_code,
                            latency_ms=duration * 1000.0,
                            error_category=f"http_{status_code or 'error'}",
                        )
                    raise GeminiError(f"Gemini request failed: {safe_msg}") from exc
                except BaseException:
                    duration = round(time.perf_counter() - start_t, 3)
                    if self.usage_tracker is not None and attempt_id is not None:
                        self.usage_tracker.finalize_attempt(
                            attempt_id,
                            status="interrupted",
                            latency_ms=duration * 1000.0,
                            error_category="interrupted",
                        )
                    raise

        if isinstance(last_error, GeminiQuotaBlockedError):
            raise GeminiRateLimitError(str(last_error)) from last_error
        status_code = _extract_status_code(last_error) if last_error else None
        safe_msg = _redact_secrets(str(last_error or "Unknown error"), self._resolved_key)
        if status_code == 429:
            raise GeminiRateLimitError(
                f"Gemini rate limit exceeded across models {candidates}: {safe_msg}"
            ) from last_error
        raise GeminiError(
            f"Gemini generation failed across models {candidates}: {safe_msg}"
        ) from last_error

    def generate_text(
        self,
        prompt: str,
        *,
        system: str | None = None,
        model: str | None = None,
        temperature: float = 0.4,
        max_output_tokens: int | None = None,
        feature: str | None = None,
        job_id: str | None = None,
    ) -> GeminiResult:
        """Generate plain text using Gemini with bounded retries and model fallback."""
        return self._generate(
            prompt,
            system=system,
            model=model,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            schema=None,
            feature=feature,
            job_id=job_id,
        )

    def generate_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        *,
        system: str | None = None,
        model: str | None = None,
        temperature: float = 0.4,
        max_output_tokens: int | None = None,
        feature: str | None = None,
        job_id: str | None = None,
    ) -> GeminiResult:
        """Generate structured JSON conforming to schema with bounded retries and model fallback."""
        return self._generate(
            prompt,
            system=system,
            model=model,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            schema=schema,
            feature=feature,
            job_id=job_id,
        )
