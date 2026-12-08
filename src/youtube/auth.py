"""Desktop OAuth 2.0 authentication and atomic token persistence for YouTube Data API v3."""

from __future__ import annotations

import logging
import shutil
import tempfile
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

YOUTUBE_SCOPES: tuple[str, ...] = (
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
)
DEFAULT_CLIENT_SECRET_PATH = Path("credentials") / "client_secret.json"
DEFAULT_TOKEN_PATH = Path("credentials") / "youtube_token.json"
EXPECTED_CHANNEL_ID = "UCCHVYZca4iaMT_Fw6Ln4WTQ"


class YouTubeAuthError(RuntimeError):
    """Raised when YouTube OAuth authentication or credential validation fails."""


class YouTubeChannelMismatchError(YouTubeAuthError):
    """Raised when the authenticated YouTube channel does not match EXPECTED_CHANNEL_ID."""


def _save_token_atomic(token_path: Path, creds: Any) -> None:
    token_path.parent.mkdir(parents=True, exist_ok=True)
    token_json = creds.to_json()
    with tempfile.TemporaryDirectory(dir=token_path.parent, prefix=".staging_yt_tok_") as tmp:
        staged = Path(tmp) / token_path.name
        staged.write_text(token_json, encoding="utf-8")
        shutil.move(str(staged), str(token_path))


def authenticate(
    *,
    client_secret_path: Path | str = DEFAULT_CLIENT_SECRET_PATH,
    token_path: Path | str = DEFAULT_TOKEN_PATH,
    scopes: tuple[str, ...] = YOUTUBE_SCOPES,
    force_reauth: bool = False,
    port: int = 0,
) -> Any:
    """Authenticate via Desktop OAuth (InstalledAppFlow) with token reuse and refresh."""
    try:
        from google.auth.exceptions import RefreshError
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
    except ImportError as exc:
        raise YouTubeAuthError(
            "Google OAuth dependencies are not installed. "
            "Install google-api-python-client, google-auth-oauthlib, and google-auth-httplib2."
        ) from exc

    secret_file = Path(client_secret_path)
    tok_file = Path(token_path)
    scope_list = list(scopes)
    creds: Any = None

    if not force_reauth and tok_file.exists():
        try:
            creds = Credentials.from_authorized_user_file(str(tok_file), scope_list)
        except (OSError, ValueError):
            logger.warning("Existing YouTube token file could not be parsed; reauthentication required.")
            creds = None

        if creds is not None and hasattr(creds, "has_scopes") and not creds.has_scopes(scope_list):
            logger.warning("Cached YouTube token lacks required scopes; reauthentication required.")
            creds = None

    if creds is not None and creds.valid:
        logger.info("Reusing valid cached YouTube OAuth credentials.")
        return creds

    if (
        creds is not None
        and getattr(creds, "expired", False)
        and getattr(creds, "refresh_token", None)
        and not force_reauth
    ):
        try:
            creds.refresh(Request())
            _save_token_atomic(tok_file, creds)
            logger.info("Refreshed YouTube OAuth credentials.")
            return creds
        except RefreshError:
            logger.warning("YouTube OAuth token refresh failed (expired or revoked); starting fresh OAuth.")
            creds = None

    if not secret_file.exists() or not secret_file.is_file():
        raise YouTubeAuthError(
            f"YouTube OAuth client secret file not found: {secret_file}"
        )

    try:
        flow = InstalledAppFlow.from_client_secrets_file(str(secret_file), scope_list)
        creds = flow.run_local_server(host="localhost", port=port)
    except Exception as exc:
        raise YouTubeAuthError(f"YouTube Desktop OAuth authentication failed: {exc}") from exc

    _save_token_atomic(tok_file, creds)
    logger.info("Completed YouTube Desktop OAuth authentication.")
    return creds
