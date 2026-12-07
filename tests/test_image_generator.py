"""Deterministic unit tests for ComfyUIClient and ImageGenerator using mocked HTTP."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.images import (  # noqa: E402
    ComfyUICheckpointError,
    ComfyUIClient,
    ComfyUIConnectionError,
    ComfyUIExecutionError,
    ComfyUITimeoutError,
    ImageGenerator,
)


class _FakeHTTPResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *_args: object) -> None:
        return None


def _ckpt_info_payload(ckpts: list[str]) -> bytes:
    return json.dumps(
        {
            "CheckpointLoaderSimple": {
                "input": {
                    "required": {
                        "ckpt_name": [ckpts],
                    }
                }
            }
        }
    ).encode("utf-8")


class TestImageGenerator(unittest.TestCase):
    def test_default_workflow_values(self) -> None:
        gen = ImageGenerator()
        workflow, seed, width, height, ckpt = gen.build_workflow(
            "A glowing nebula in deep space",
            seed=42,
        )
        self.assertEqual(seed, 42)
        self.assertEqual(width, 512)
        self.assertEqual(height, 896)
        self.assertEqual(ckpt, "v1-5-pruned-emaonly.safetensors")

        self.assertEqual(workflow["1"]["class_type"], "CheckpointLoaderSimple")
        self.assertEqual(workflow["2"]["class_type"], "CLIPTextEncode")
        self.assertEqual(workflow["3"]["class_type"], "CLIPTextEncode")
        self.assertEqual(workflow["4"]["class_type"], "EmptyLatentImage")
        self.assertEqual(workflow["5"]["class_type"], "KSampler")
        self.assertEqual(workflow["6"]["class_type"], "VAEDecode")
        self.assertEqual(workflow["7"]["class_type"], "SaveImage")

        self.assertEqual(workflow["4"]["inputs"]["batch_size"], 1)
        self.assertEqual(workflow["5"]["inputs"]["steps"], 25)
        self.assertEqual(workflow["5"]["inputs"]["cfg"], 7.0)
        self.assertEqual(workflow["5"]["inputs"]["sampler_name"], "dpmpp_2m")
        self.assertEqual(workflow["5"]["inputs"]["scheduler"], "karras")
        self.assertEqual(workflow["5"]["inputs"]["denoise"], 1.0)

    def test_generate_success_with_mocked_http(self) -> None:
        fake_png = b"\x89PNG\r\n\x1a\nfakeimagebytes"
        seen_urls: list[str] = []

        def fake_urlopen(req, timeout=None):  # type: ignore[no-untyped-def]
            url = req.full_url
            seen_urls.append(url)
            if url.endswith("/object_info/CheckpointLoaderSimple"):
                return _FakeHTTPResponse(_ckpt_info_payload(["v1-5-pruned-emaonly.safetensors"]))
            if url.endswith("/prompt"):
                body = json.loads(req.data.decode("utf-8"))
                self.assertEqual(body["prompt"]["2"]["inputs"]["text"], "Cinematic coastal cliffs")
                self.assertEqual(body["prompt"]["3"]["inputs"]["text"], "no fog")
                self.assertEqual(body["prompt"]["5"]["inputs"]["seed"], 12345)
                return _FakeHTTPResponse(json.dumps({"prompt_id": "pid-123"}).encode("utf-8"))
            if url.endswith("/history/pid-123"):
                history = {
                    "pid-123": {
                        "status": {"status_str": "success", "completed": True},
                        "outputs": {
                            "7": {
                                "images": [
                                    {"filename": "out_0001.png", "subfolder": "", "type": "output"}
                                ]
                            }
                        },
                    }
                }
                return _FakeHTTPResponse(json.dumps(history).encode("utf-8"))
            if "/view?" in url:
                return _FakeHTTPResponse(fake_png)
            raise AssertionError(f"Unexpected URL: {url}")

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            client = ComfyUIClient(base_url="http://127.0.0.1:8188", poll_interval=0.0)
            with tempfile.TemporaryDirectory() as tmpdir:
                gen = ImageGenerator(client=client, output_dir=Path(tmpdir))
                result = gen.generate(
                    "Cinematic coastal cliffs",
                    negative_prompt="no fog",
                    seed=12345,
                    width=512,
                    height=896,
                    steps=20,
                    cfg=6.5,
                )
                self.assertTrue(result.output_path.exists())
                self.assertEqual(result.output_path.read_bytes(), fake_png)
                self.assertEqual(result.seed, 12345)
                self.assertEqual(result.width, 512)
                self.assertEqual(result.height, 896)
                self.assertGreaterEqual(result.generation_time, 0.0)

        self.assertEqual(len(seen_urls), 4)

    def test_handles_server_unavailable(self) -> None:
        def refuse_urlopen(req, timeout=None):  # type: ignore[no-untyped-def]
            raise urllib.error.URLError("Connection refused")

        with patch("urllib.request.urlopen", side_effect=refuse_urlopen):
            gen = ImageGenerator()
            with self.assertRaises(ComfyUIConnectionError):
                gen.generate("Test prompt", seed=1)

    def test_handles_missing_checkpoint(self) -> None:
        def fake_urlopen(req, timeout=None):  # type: ignore[no-untyped-def]
            return _FakeHTTPResponse(_ckpt_info_payload(["other-model.safetensors"]))

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            gen = ImageGenerator()
            with self.assertRaises(ComfyUICheckpointError):
                gen.generate("Test prompt", seed=1)

    def test_handles_execution_error(self) -> None:
        def fake_urlopen(req, timeout=None):  # type: ignore[no-untyped-def]
            url = req.full_url
            if url.endswith("/object_info/CheckpointLoaderSimple"):
                return _FakeHTTPResponse(_ckpt_info_payload(["v1-5-pruned-emaonly.safetensors"]))
            if url.endswith("/prompt"):
                return _FakeHTTPResponse(json.dumps({"prompt_id": "pid-err"}).encode("utf-8"))
            if url.endswith("/history/pid-err"):
                history = {
                    "pid-err": {
                        "status": {"status_str": "error", "messages": ["CUDA out of memory"]},
                        "outputs": {},
                    }
                }
                return _FakeHTTPResponse(json.dumps(history).encode("utf-8"))
            raise AssertionError(f"Unexpected URL: {url}")

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            client = ComfyUIClient(poll_interval=0.0)
            gen = ImageGenerator(client=client)
            with self.assertRaises(ComfyUIExecutionError) as ctx:
                gen.generate("Test prompt", seed=1)
            self.assertIn("CUDA out of memory", str(ctx.exception))

    def test_handles_poll_timeout(self) -> None:
        def fake_urlopen(req, timeout=None):  # type: ignore[no-untyped-def]
            url = req.full_url
            if url.endswith("/object_info/CheckpointLoaderSimple"):
                return _FakeHTTPResponse(_ckpt_info_payload(["v1-5-pruned-emaonly.safetensors"]))
            if url.endswith("/prompt"):
                return _FakeHTTPResponse(json.dumps({"prompt_id": "pid-slow"}).encode("utf-8"))
            if url.endswith("/history/pid-slow"):
                return _FakeHTTPResponse(b"{}")
            raise AssertionError(f"Unexpected URL: {url}")

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            client = ComfyUIClient(poll_interval=0.01, generation_timeout=0.02)
            gen = ImageGenerator(client=client)
            with self.assertRaises(ComfyUITimeoutError):
                gen.generate("Test prompt", seed=1)

    def test_validates_invalid_parameters(self) -> None:
        gen = ImageGenerator()
        with self.assertRaises(ValueError):
            gen.build_workflow("   ")
        with self.assertRaises(ValueError):
            gen.build_workflow("Valid prompt", width=510, height=896)
        with self.assertRaises(ValueError):
            gen.build_workflow("Valid prompt", steps=0)


if __name__ == "__main__":
    unittest.main()
