"""Deterministic unit tests for multi-shot image generation, recovery, and contact sheets."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.images.comfyui_client import ComfyUIExecutionError  # noqa: E402
from src.images.generator import ImageResult  # noqa: E402
from src.images.shot_images import (  # noqa: E402
    ShotImageError,
    build_contact_sheet,
    generate_shot_images,
)


def _write_shot_manifest(root: Path, shot_count: int = 3) -> Path:
    img_dir = root / "images" / "earth_test"
    img_dir.mkdir(parents=True, exist_ok=True)
    # Existing scene-level files that must remain untouched
    (img_dir / "scene_01.png").write_bytes(b"LEGACY_SCENE")
    (img_dir / "image_manifest.json").write_text('{"legacy": true}', encoding="utf-8")

    shots = [
        {
            "shot_id": idx,
            "scene_id": (idx + 1) // 2,
            "start_time": float(idx - 1) * 2.5,
            "end_time": float(idx) * 2.5,
            "duration": 2.5,
            "image_prompt": f"Shot {idx} prompt, 9:16 vertical",
            "negative_prompt": f"Shot {idx} negative",
            "camera_movement": "zoom_in",
        }
        for idx in range(1, shot_count + 1)
    ]
    manifest_path = img_dir / "shot_manifest.json"
    manifest_path.write_text(
        json.dumps({"script_id": "earth_test", "shots": shots}, indent=2),
        encoding="utf-8",
    )
    return manifest_path


class _MockImageGen:
    checkpoint = "v1-5-pruned-emaonly.safetensors"
    width = 512
    height = 896
    steps = 25
    cfg = 7.0
    sampler_name = "dpmpp_2m"
    scheduler = "karras"
    denoise = 1.0
    negative_prompt = "default_neg"
    client = None

    def __init__(self, fail_on_call: int | None = None) -> None:
        self.fail_on_call = fail_on_call
        self.calls: list[dict[str, object]] = []

    def generate(
        self,
        positive_prompt: str,
        *,
        output_path: Path | str | None = None,
        negative_prompt: str | None = None,
        seed: int | None = None,
    ) -> ImageResult:
        call_idx = len(self.calls) + 1
        self.calls.append(
            {
                "prompt": positive_prompt,
                "negative_prompt": negative_prompt,
                "output_path": str(output_path),
                "seed": seed,
            }
        )
        if self.fail_on_call is not None and call_idx == self.fail_on_call:
            raise ComfyUIExecutionError(f"Simulated failure on call {call_idx}")

        out = Path(output_path)  # type: ignore[arg-type]
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(f"PNG_{seed}".encode("ascii"))
        return ImageResult(
            output_path=out,
            seed=int(seed or 0),
            width=512,
            height=896,
            generation_time=1.5,
        )


def _minimal_png(width: int = 512, height: int = 896) -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + ihdr + b"\x00\x00\x00\x00"


class _FakeHTTPResp:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> "_FakeHTTPResp":
        return self

    def __exit__(self, *_args: object) -> None:
        return None


class TestShotImages(unittest.TestCase):
    def test_generation_reuse_prompt_invalidation_and_seed_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            shot_manifest = _write_shot_manifest(root, shot_count=3)
            output_root = root / "images"

            gen1 = _MockImageGen()
            res1 = generate_shot_images(shot_manifest, generator=gen1, output_root=output_root)  # type: ignore[arg-type]
            self.assertEqual(res1["generated_count"], 3)
            self.assertEqual(res1["reused_count"], 0)
            self.assertEqual(len(gen1.calls), 3)
            self.assertEqual(gen1.calls[0]["negative_prompt"], "Shot 1 negative")
            self.assertTrue((output_root / "earth_test" / "shots" / "shot_01.png").exists())

            # Legacy scene-level outputs remain intact
            self.assertEqual((output_root / "earth_test" / "scene_01.png").read_bytes(), b"LEGACY_SCENE")
            self.assertEqual((output_root / "earth_test" / "image_manifest.json").read_text(encoding="utf-8"), '{"legacy": true}')

            # Second run with unchanged prompts reuses all 3 images
            gen2 = _MockImageGen()
            res2 = generate_shot_images(shot_manifest, generator=gen2, output_root=output_root)  # type: ignore[arg-type]
            self.assertEqual(res2["generated_count"], 0)
            self.assertEqual(res2["reused_count"], 3)
            self.assertEqual(len(gen2.calls), 0)

            # Change prompt on shot 2 -> only shot 2 regenerates
            data = json.loads(shot_manifest.read_text(encoding="utf-8"))
            data["shots"][1]["image_prompt"] = "Updated shot 2 prompt"
            shot_manifest.write_text(json.dumps(data, indent=2), encoding="utf-8")

            gen3 = _MockImageGen()
            res3 = generate_shot_images(shot_manifest, generator=gen3, output_root=output_root)  # type: ignore[arg-type]
            self.assertEqual(res3["generated_count"], 1)
            self.assertEqual(res3["reused_count"], 2)
            self.assertEqual(gen3.calls[0]["prompt"], "Updated shot 2 prompt")

            # Regenerate shot 1 with a new explicit seed
            gen4 = _MockImageGen()
            res4 = generate_shot_images(
                shot_manifest,
                generator=gen4,  # type: ignore[arg-type]
                output_root=output_root,
                seed_overrides={1: 999999},
                regenerate_shots={1},
            )
            self.assertEqual(res4["generated_count"], 1)
            self.assertEqual(res4["shots"][0]["seed"], 999999)

    def test_recovery_after_interrupted_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            shot_manifest = _write_shot_manifest(root, shot_count=3)
            output_root = root / "images"

            failing_gen = _MockImageGen(fail_on_call=3)
            with self.assertRaises(ShotImageError):
                generate_shot_images(shot_manifest, generator=failing_gen, output_root=output_root)  # type: ignore[arg-type]

            # Shots 1 and 2 were checkpointed in shot_image_manifest.json
            recovery_gen = _MockImageGen()
            recovered = generate_shot_images(
                shot_manifest,
                generator=recovery_gen,  # type: ignore[arg-type]
                output_root=output_root,
            )
            self.assertEqual(recovered["reused_count"], 2)
            self.assertEqual(recovered["generated_count"], 1)
            self.assertEqual(len(recovery_gen.calls), 1)
            self.assertEqual(recovery_gen.calls[0]["prompt"], "Shot 3 prompt, 9:16 vertical")

    def test_build_contact_sheet_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            img1 = root / "shot_01.png"
            img2 = root / "shot_02.png"
            img1.write_bytes(b"PNG1")
            img2.write_bytes(b"PNG2")
            manifest = root / "shot_image_manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "shots": [
                            {"shot_id": 1, "image_path": str(img1)},
                            {"shot_id": 2, "image_path": str(img2)},
                        ]
                    }
                ),
                encoding="utf-8",
            )

            seen_args: list[list[str]] = []

            def fake_run(args, capture_output=True, text=True, timeout=None, check=False):  # type: ignore[no-untyped-def]
                seen_args.append(list(args))
                Path(args[-1]).write_bytes(b"SHEET_PNG")
                return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

            with patch("subprocess.run", side_effect=fake_run):
                sheet_path = build_contact_sheet(manifest, columns=2)
                self.assertTrue(sheet_path.exists())
                self.assertIn("Shot 01", " ".join(seen_args[0]))
                self.assertIn("tile=2x1", " ".join(seen_args[0]))

    def test_hybrid_sources_and_rights_enforcement_without_network(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            local_png = root / "earth_local.png"
            local_png.write_bytes(_minimal_png(1080, 1920))

            img_dir = root / "images" / "hybrid_test"
            img_dir.mkdir(parents=True, exist_ok=True)
            manifest_path = img_dir / "shot_manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "script_id": "hybrid_test",
                        "shots": [
                            {
                                "shot_id": 1,
                                "scene_id": 1,
                                "start_time": 0.0,
                                "end_time": 2.5,
                                "duration": 2.5,
                                "source_type": "ai_generated",
                                "image_prompt": "Earth from space",
                                "camera_movement": "zoom_in",
                            },
                            {
                                "shot_id": 2,
                                "scene_id": 1,
                                "start_time": 2.5,
                                "end_time": 5.0,
                                "duration": 2.5,
                                "source_type": "local_image",
                                "local_path": str(local_png),
                                "license": "CC0 1.0",
                                "attribution": "Local Observatory Archive",
                                "rights_confirmed": True,
                                "camera_movement": "static",
                            },
                            {
                                "shot_id": 3,
                                "scene_id": 2,
                                "start_time": 5.0,
                                "end_time": 8.0,
                                "duration": 3.0,
                                "source_type": "remote_image",
                                "source_url": "https://images-assets.nasa.gov/image/iss065e001/iss065e001~orig.jpg",
                                "approved_url": True,
                                "license": "NASA Media Usage Guidelines (Non-Commercial)",
                                "credit": "NASA/ISS Crew",
                                "rights_confirmed": True,
                                "camera_movement": "pan_left",
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            gen = _MockImageGen()
            with patch("urllib.request.urlopen", return_value=_FakeHTTPResp(_minimal_png(512, 896))):
                res = generate_shot_images(manifest_path, generator=gen, output_root=root / "images")  # type: ignore[arg-type]

            self.assertEqual(len(gen.calls), 1)
            self.assertEqual(res["shots"][0]["source_type"], "ai_generated")
            self.assertEqual(res["shots"][1]["source_type"], "local_image")
            self.assertEqual(res["shots"][1]["license"], "CC0 1.0")
            self.assertEqual(res["shots"][2]["source_type"], "remote_image")
            self.assertEqual(res["shots"][2]["credit"], "NASA/ISS Crew")

            # Unconfirmed rights on NASA URL must be rejected WITHOUT making any HTTP call
            bad_manifest = root / "bad_remote.json"
            bad_manifest.write_text(
                json.dumps(
                    {
                        "script_id": "bad_remote",
                        "shots": [
                            {
                                "shot_id": 1,
                                "scene_id": 1,
                                "source_type": "remote_image",
                                "source_url": "https://images-assets.nasa.gov/image/test.jpg",
                                "approved_url": True,
                                "license": "Unknown",
                                "credit": "NASA",
                                "rights_confirmed": False,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with patch("urllib.request.urlopen", side_effect=AssertionError("Network must not be called")):
                with self.assertRaises(ShotImageError) as ctx:
                    generate_shot_images(bad_manifest, generator=gen, output_root=root / "images")  # type: ignore[arg-type]
                self.assertIn("rights_confirmed", str(ctx.exception))

            # Unapproved URL must also be rejected without network call
            unapproved_manifest = root / "unapproved_remote.json"
            unapproved_manifest.write_text(
                json.dumps(
                    {
                        "script_id": "unapproved_remote",
                        "shots": [
                            {
                                "shot_id": 1,
                                "scene_id": 1,
                                "source_type": "remote_image",
                                "source_url": "https://example.com/earth.png",
                                "approved_url": False,
                                "license": "CC-BY-4.0",
                                "credit": "Photographer",
                                "rights_confirmed": True,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with patch("urllib.request.urlopen", side_effect=AssertionError("Network must not be called")):
                with self.assertRaises(ShotImageError) as ctx2:
                    generate_shot_images(unapproved_manifest, generator=gen, output_root=root / "images")  # type: ignore[arg-type]
                self.assertIn("approved_url", str(ctx2.exception))


if __name__ == "__main__":
    unittest.main()
