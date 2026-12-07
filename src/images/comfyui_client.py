"""Standard-library HTTP client for a local ComfyUI server."""

from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any

DEFAULT_COMFYUI_URL = "http://127.0.0.1:8188"


class ComfyUIError(Exception):
    """Base exception for ComfyUI client errors."""


class ComfyUIConnectionError(ComfyUIError):
    """Raised when the local ComfyUI server cannot be reached."""


class ComfyUITimeoutError(ComfyUIError):
    """Raised when a ComfyUI HTTP request or generation poll times out."""


class ComfyUICheckpointError(ComfyUIError):
    """Raised when the requested checkpoint model is missing on the ComfyUI server."""


class ComfyUIExecutionError(ComfyUIError):
    """Raised when ComfyUI fails to queue or execute a workflow."""


class ComfyUIClient:
    """Lightweight urllib-based client for ComfyUI's REST API."""

    def __init__(
        self,
        base_url: str = DEFAULT_COMFYUI_URL,
        request_timeout: float = 15.0,
        poll_interval: float = 0.5,
        generation_timeout: float = 180.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.request_timeout = request_timeout
        self.poll_interval = poll_interval
        self.generation_timeout = generation_timeout

    def _request_bytes(
        self,
        path: str,
        payload: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> bytes:
        url = f"{self.base_url}{path}"
        effective_timeout = self.request_timeout if timeout is None else timeout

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
                return resp.read()
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace").strip()
            except OSError:
                pass
            msg = f"ComfyUI HTTP {exc.code} for {path}"
            if detail:
                msg = f"{msg}: {detail}"
            raise ComfyUIExecutionError(msg) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise ComfyUITimeoutError(
                    f"ComfyUI request to {url} timed out after {effective_timeout}s"
                ) from exc
            raise ComfyUIConnectionError(
                f"Failed to connect to ComfyUI at {url}: {exc.reason}"
            ) from exc
        except (TimeoutError, socket.timeout) as exc:
            raise ComfyUITimeoutError(
                f"ComfyUI request to {url} timed out after {effective_timeout}s"
            ) from exc
        except OSError as exc:
            raise ComfyUIConnectionError(
                f"Network error communicating with ComfyUI at {url}: {exc}"
            ) from exc

    def _request_json(
        self,
        path: str,
        payload: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        raw = self._request_bytes(path, payload=payload, timeout=timeout)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ComfyUIExecutionError(f"Invalid JSON from ComfyUI at {path}: {exc}") from exc

        if not isinstance(parsed, dict):
            raise ComfyUIExecutionError(
                f"Expected JSON object from ComfyUI at {path}, got {type(parsed).__name__}"
            )
        return parsed

    def list_checkpoints(self) -> list[str]:
        """Verify server connectivity and return available checkpoint filenames."""
        info = self._request_json("/object_info/CheckpointLoaderSimple")
        loader = info.get("CheckpointLoaderSimple")
        if not isinstance(loader, dict):
            raise ComfyUIExecutionError("Unexpected /object_info/CheckpointLoaderSimple payload")

        try:
            ckpt_list = loader["input"]["required"]["ckpt_name"][0]
        except (KeyError, IndexError, TypeError) as exc:
            raise ComfyUIExecutionError(
                "Malformed checkpoint list in /object_info/CheckpointLoaderSimple"
            ) from exc

        if not isinstance(ckpt_list, list):
            raise ComfyUIExecutionError("Checkpoint list must be a JSON array")

        return [str(name) for name in ckpt_list]

    def check_checkpoint(self, checkpoint_name: str) -> None:
        """Verify server connectivity and confirm the requested checkpoint exists."""
        available = self.list_checkpoints()
        if checkpoint_name not in available:
            raise ComfyUICheckpointError(
                f"Checkpoint {checkpoint_name!r} not found on ComfyUI server. "
                f"Available: {available}"
            )

    def queue_prompt(self, workflow: dict[str, Any], client_id: str | None = None) -> str:
        """Submit an API-format workflow via POST /prompt and return its prompt_id."""
        cid = client_id or str(uuid.uuid4())
        resp = self._request_json("/prompt", payload={"prompt": workflow, "client_id": cid})

        node_errors = resp.get("node_errors")
        if node_errors:
            raise ComfyUIExecutionError(f"ComfyUI node validation errors: {node_errors}")

        prompt_id = resp.get("prompt_id")
        if not isinstance(prompt_id, str) or not prompt_id.strip():
            raise ComfyUIExecutionError(f"ComfyUI /prompt response missing prompt_id: {resp}")

        return prompt_id

    def wait_for_images(
        self,
        prompt_id: str,
        *,
        timeout: float | None = None,
    ) -> list[dict[str, str]]:
        """Poll GET /history/{prompt_id} until images are ready or timeout/error occurs."""
        effective_timeout = self.generation_timeout if timeout is None else timeout
        deadline = time.monotonic() + effective_timeout

        while True:
            history = self._request_json(f"/history/{urllib.parse.quote(prompt_id)}")
            entry = history.get(prompt_id)

            if isinstance(entry, dict):
                status = entry.get("status")
                if isinstance(status, dict) and status.get("status_str") == "error":
                    messages = status.get("messages", [])
                    raise ComfyUIExecutionError(
                        f"ComfyUI execution failed for {prompt_id}: {messages}"
                    )

                outputs = entry.get("outputs")
                if isinstance(outputs, dict) and outputs:
                    images: list[dict[str, str]] = []
                    for node_output in outputs.values():
                        if isinstance(node_output, dict):
                            for img in node_output.get("images", []):
                                if isinstance(img, dict) and isinstance(img.get("filename"), str):
                                    images.append(
                                        {
                                            "filename": img["filename"],
                                            "subfolder": str(img.get("subfolder", "")),
                                            "type": str(img.get("type", "output")),
                                        }
                                    )
                    if images:
                        return images

                if isinstance(status, dict) and status.get("completed") is True:
                    raise ComfyUIExecutionError(
                        f"ComfyUI prompt {prompt_id} completed without producing any images"
                    )

            if time.monotonic() >= deadline:
                raise ComfyUITimeoutError(
                    f"ComfyUI generation {prompt_id} timed out after {effective_timeout}s"
                )
            time.sleep(self.poll_interval)

    def fetch_image(
        self,
        filename: str,
        *,
        subfolder: str = "",
        image_type: str = "output",
    ) -> bytes:
        """Download a generated image from GET /view."""
        query = urllib.parse.urlencode(
            {"filename": filename, "subfolder": subfolder, "type": image_type}
        )
        return self._request_bytes(f"/view?{query}")
