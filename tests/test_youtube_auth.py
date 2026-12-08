"""Unit tests for YouTube Desktop OAuth authentication and channel verification."""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.youtube import (  # noqa: E402
    EXPECTED_CHANNEL_ID,
    YOUTUBE_SCOPES,
    ChannelInfo,
    YouTubeAuthError,
    YouTubeChannelMismatchError,
    YouTubeClient,
    authenticate,
)


class _FakeRefreshError(Exception):
    pass


def _build_fake_google_modules(
    *,
    cached_creds: MagicMock | None = None,
    flow_creds: MagicMock | None = None,
    discovery_service: MagicMock | None = None,
) -> dict[str, types.ModuleType]:
    google_mod = types.ModuleType("google")
    auth_mod = types.ModuleType("google.auth")
    auth_exc_mod = types.ModuleType("google.auth.exceptions")
    auth_exc_mod.RefreshError = _FakeRefreshError  # type: ignore[attr-defined]
    auth_req_mod = types.ModuleType("google.auth.transport.requests")
    auth_req_mod.Request = MagicMock(name="Request")  # type: ignore[attr-defined]
    auth_transport_mod = types.ModuleType("google.auth.transport")
    oauth2_mod = types.ModuleType("google.oauth2")
    creds_mod = types.ModuleType("google.oauth2.credentials")
    creds_cls = MagicMock(name="Credentials")
    if cached_creds is not None:
        creds_cls.from_authorized_user_file.return_value = cached_creds
    creds_mod.Credentials = creds_cls  # type: ignore[attr-defined]

    oauthlib_mod = types.ModuleType("google_auth_oauthlib")
    flow_mod = types.ModuleType("google_auth_oauthlib.flow")
    flow_cls = MagicMock(name="InstalledAppFlow")
    if flow_creds is not None:
        flow_instance = MagicMock()
        flow_instance.run_local_server.return_value = flow_creds
        flow_cls.from_client_secrets_file.return_value = flow_instance
    flow_mod.InstalledAppFlow = flow_cls  # type: ignore[attr-defined]

    apiclient_mod = types.ModuleType("googleapiclient")
    discovery_mod = types.ModuleType("googleapiclient.discovery")
    build_fn = MagicMock(name="build")
    if discovery_service is not None:
        build_fn.return_value = discovery_service
    discovery_mod.build = build_fn  # type: ignore[attr-defined]

    return {
        "google": google_mod,
        "google.auth": auth_mod,
        "google.auth.exceptions": auth_exc_mod,
        "google.auth.transport": auth_transport_mod,
        "google.auth.transport.requests": auth_req_mod,
        "google.oauth2": oauth2_mod,
        "google.oauth2.credentials": creds_mod,
        "google_auth_oauthlib": oauthlib_mod,
        "google_auth_oauthlib.flow": flow_mod,
        "googleapiclient": apiclient_mod,
        "googleapiclient.discovery": discovery_mod,
    }


class TestYouTubeAuth(unittest.TestCase):
    def test_scopes_and_expected_channel_constant(self) -> None:
        self.assertEqual(
            YOUTUBE_SCOPES,
            (
                "https://www.googleapis.com/auth/youtube.upload",
                "https://www.googleapis.com/auth/youtube.readonly",
            ),
        )
        self.assertEqual(EXPECTED_CHANNEL_ID, "UCCHVYZca4iaMT_Fw6Ln4WTQ")

    def test_fresh_desktop_oauth_and_atomic_token_save(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            secret_path = root / "client_secret.json"
            token_path = root / "youtube_token.json"
            secret_path.write_text('{"installed": {"client_id": "dummy"}}', encoding="utf-8")

            flow_creds = MagicMock()
            flow_creds.valid = True
            flow_creds.to_json.return_value = json.dumps({"token": "SECRET_TOKEN_VALUE"})
            fake_mods = _build_fake_google_modules(flow_creds=flow_creds)

            with (
                patch.dict(sys.modules, fake_mods),
                self.assertLogs("src.youtube.auth", level="INFO") as logs,
            ):
                creds = authenticate(
                    client_secret_path=secret_path,
                    token_path=token_path,
                )

            self.assertIs(creds, flow_creds)
            self.assertTrue(token_path.exists())
            self.assertIn("SECRET_TOKEN_VALUE", token_path.read_text(encoding="utf-8"))
            flow_cls = fake_mods["google_auth_oauthlib.flow"].InstalledAppFlow
            flow_cls.from_client_secrets_file.assert_called_once_with(
                str(secret_path), list(YOUTUBE_SCOPES)
            )
            flow_cls.from_client_secrets_file.return_value.run_local_server.assert_called_once_with(
                host="localhost", port=0
            )
            self.assertFalse(any("SECRET_TOKEN_VALUE" in line for line in logs.output))

    def test_reuses_valid_cached_token(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            secret_path = root / "client_secret.json"
            token_path = root / "youtube_token.json"
            token_path.write_text('{"token": "cached"}', encoding="utf-8")

            cached_creds = MagicMock()
            cached_creds.valid = True
            cached_creds.has_scopes.return_value = True
            fake_mods = _build_fake_google_modules(cached_creds=cached_creds)

            with patch.dict(sys.modules, fake_mods):
                creds = authenticate(
                    client_secret_path=secret_path,
                    token_path=token_path,
                )

            self.assertIs(creds, cached_creds)
            fake_mods["google_auth_oauthlib.flow"].InstalledAppFlow.from_client_secrets_file.assert_not_called()

    def test_refreshes_expired_token_and_saves_atomically(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            secret_path = root / "client_secret.json"
            token_path = root / "youtube_token.json"
            token_path.write_text('{"token": "old"}', encoding="utf-8")

            cached_creds = MagicMock()
            cached_creds.valid = False
            cached_creds.expired = True
            cached_creds.refresh_token = "refresh_tok"
            cached_creds.has_scopes.return_value = True
            cached_creds.to_json.return_value = json.dumps({"token": "refreshed"})
            fake_mods = _build_fake_google_modules(cached_creds=cached_creds)

            with patch.dict(sys.modules, fake_mods):
                creds = authenticate(
                    client_secret_path=secret_path,
                    token_path=token_path,
                )

            self.assertIs(creds, cached_creds)
            cached_creds.refresh.assert_called_once()
            self.assertEqual(json.loads(token_path.read_text(encoding="utf-8"))["token"], "refreshed")

    def test_revoked_token_refresh_error_triggers_reauth(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            secret_path = root / "client_secret.json"
            token_path = root / "youtube_token.json"
            secret_path.write_text('{"installed": {}}', encoding="utf-8")
            token_path.write_text('{"token": "revoked"}', encoding="utf-8")

            cached_creds = MagicMock()
            cached_creds.valid = False
            cached_creds.expired = True
            cached_creds.refresh_token = "revoked_refresh"
            cached_creds.has_scopes.return_value = True
            cached_creds.refresh.side_effect = _FakeRefreshError("revoked")

            flow_creds = MagicMock()
            flow_creds.valid = True
            flow_creds.to_json.return_value = json.dumps({"token": "new_token"})
            fake_mods = _build_fake_google_modules(
                cached_creds=cached_creds, flow_creds=flow_creds
            )

            with patch.dict(sys.modules, fake_mods):
                creds = authenticate(
                    client_secret_path=secret_path,
                    token_path=token_path,
                )

            self.assertIs(creds, flow_creds)
            self.assertEqual(json.loads(token_path.read_text(encoding="utf-8"))["token"], "new_token")

    def test_force_reauth_bypasses_cached_token(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            secret_path = root / "client_secret.json"
            token_path = root / "youtube_token.json"
            secret_path.write_text('{"installed": {}}', encoding="utf-8")
            token_path.write_text('{"token": "cached"}', encoding="utf-8")

            cached_creds = MagicMock()
            cached_creds.valid = True
            flow_creds = MagicMock()
            flow_creds.valid = True
            flow_creds.to_json.return_value = json.dumps({"token": "forced"})
            fake_mods = _build_fake_google_modules(
                cached_creds=cached_creds, flow_creds=flow_creds
            )

            with patch.dict(sys.modules, fake_mods):
                creds = authenticate(
                    client_secret_path=secret_path,
                    token_path=token_path,
                    force_reauth=True,
                )

            self.assertIs(creds, flow_creds)
            fake_mods["google.oauth2.credentials"].Credentials.from_authorized_user_file.assert_not_called()

    def test_missing_client_secret_raises_clear_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_mods = _build_fake_google_modules()
            with patch.dict(sys.modules, fake_mods):
                with self.assertRaises(YouTubeAuthError) as ctx:
                    authenticate(
                        client_secret_path=root / "missing_secret.json",
                        token_path=root / "youtube_token.json",
                    )
            self.assertIn("not found", str(ctx.exception))

    def test_verify_channel_succeeds_for_expected_channel(self) -> None:
        service = MagicMock()
        service.channels.return_value.list.return_value.execute.return_value = {
            "items": [
                {
                    "id": EXPECTED_CHANNEL_ID,
                    "snippet": {"title": "ScienceShorts AI"},
                }
            ]
        }
        client = YouTubeClient(credentials=MagicMock(), service=service)
        info = client.verify_channel()
        self.assertEqual(
            info,
            ChannelInfo(channel_id=EXPECTED_CHANNEL_ID, title="ScienceShorts AI"),
        )
        service.channels.return_value.list.assert_called_once_with(
            part="snippet", mine=True
        )
        self.assertEqual(client.require_verified_channel(), info)

    def test_verify_channel_blocks_mismatched_channel(self) -> None:
        service = MagicMock()
        service.channels.return_value.list.return_value.execute.return_value = {
            "items": [
                {
                    "id": "UCWRONGCHANNEL00000000000",
                    "snippet": {"title": "Wrong Channel"},
                }
            ]
        }
        client = YouTubeClient(credentials=MagicMock(), service=service)
        with self.assertRaises(YouTubeChannelMismatchError):
            client.verify_channel()
        with self.assertRaises(YouTubeChannelMismatchError):
            client.require_verified_channel()

    def test_verify_channel_raises_when_no_channel_returned(self) -> None:
        service = MagicMock()
        service.channels.return_value.list.return_value.execute.return_value = {"items": []}
        client = YouTubeClient(credentials=MagicMock(), service=service)
        with self.assertRaises(YouTubeAuthError):
            client.verify_channel()


if __name__ == "__main__":
    unittest.main()
