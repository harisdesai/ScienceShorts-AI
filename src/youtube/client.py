"""Minimal YouTube Data API v3 client with strict channel verification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.youtube.auth import (
    DEFAULT_CLIENT_SECRET_PATH,
    DEFAULT_TOKEN_PATH,
    EXPECTED_CHANNEL_ID,
    YOUTUBE_SCOPES,
    YouTubeAuthError,
    YouTubeChannelMismatchError,
    authenticate,
)


@dataclass(frozen=True)
class ChannelInfo:
    """Verified YouTube channel identity."""

    channel_id: str
    title: str


@dataclass(frozen=True)
class VideoStatusInfo:
    """Verified remote YouTube video metadata from videos.list."""

    video_id: str
    channel_id: str
    title: str
    privacy_status: str
    upload_status: str
    published_at: str = ""


class YouTubeClient:
    """Authenticated YouTube API v3 wrapper enforcing expected channel verification."""

    def __init__(
        self,
        *,
        credentials: Any | None = None,
        expected_channel_id: str = EXPECTED_CHANNEL_ID,
        client_secret_path: Path | str = DEFAULT_CLIENT_SECRET_PATH,
        token_path: Path | str = DEFAULT_TOKEN_PATH,
        scopes: tuple[str, ...] = YOUTUBE_SCOPES,
        force_reauth: bool = False,
        service: Any | None = None,
    ) -> None:
        self.credentials = credentials
        self.expected_channel_id = expected_channel_id
        self.client_secret_path = Path(client_secret_path)
        self.token_path = Path(token_path)
        self.scopes = scopes
        self.force_reauth = force_reauth
        self._service = service
        self._verified_channel: ChannelInfo | None = None

    def _get_service(self) -> Any:
        if self._service is not None:
            return self._service

        if self.credentials is None:
            self.credentials = authenticate(
                client_secret_path=self.client_secret_path,
                token_path=self.token_path,
                scopes=self.scopes,
                force_reauth=self.force_reauth,
            )

        try:
            from googleapiclient.discovery import build
        except ImportError as exc:
            raise YouTubeAuthError(
                "google-api-python-client is not installed."
            ) from exc

        self._service = build(
            "youtube",
            "v3",
            credentials=self.credentials,
            cache_discovery=False,
        )
        return self._service

    def verify_channel(self) -> ChannelInfo:
        """Verify the authenticated account owns EXPECTED_CHANNEL_ID via channels.list(mine=True)."""
        service = self._get_service()
        try:
            response = (
                service.channels()
                .list(part="snippet", mine=True)
                .execute()
            )
        except Exception as exc:
            raise YouTubeAuthError(f"Failed to query authenticated YouTube channel: {exc}") from exc

        items = response.get("items") if isinstance(response, dict) else None
        if not items:
            raise YouTubeAuthError(
                "Authenticated Google account has no associated YouTube channel."
            )

        channel = items[0]
        channel_id = str(channel.get("id") or "").strip()
        title = str((channel.get("snippet") or {}).get("title") or "").strip()
        if not channel_id:
            raise YouTubeAuthError("YouTube API returned a channel record without an ID.")

        if self.expected_channel_id and channel_id != self.expected_channel_id:
            self._verified_channel = None
            raise YouTubeChannelMismatchError(
                f"Authenticated YouTube channel {channel_id!r} ({title!r}) does not match "
                f"expected channel {self.expected_channel_id!r}. Further operations are blocked."
            )

        info = ChannelInfo(channel_id=channel_id, title=title)
        self._verified_channel = info
        return info

    def require_verified_channel(self) -> ChannelInfo:
        """Return verified ChannelInfo or raise YouTubeAuthError if unverified or mismatched."""
        if self._verified_channel is not None:
            return self._verified_channel
        return self.verify_channel()

    def get_video_status(self, video_id: str) -> VideoStatusInfo:
        """Fetch and verify ownership, title, and visibility of a YouTube video via videos.list."""
        clean_id = video_id.strip()
        if not clean_id:
            raise YouTubeAuthError("A non-empty YouTube video ID is required.")

        verified_channel = self.require_verified_channel()
        service = self._get_service()
        try:
            response = (
                service.videos()
                .list(part="snippet,status", id=clean_id)
                .execute()
            )
        except Exception as exc:
            raise YouTubeAuthError(
                f"Failed to query YouTube video '{clean_id}': {exc}"
            ) from exc

        items = response.get("items") if isinstance(response, dict) else None
        if not items:
            raise YouTubeAuthError(
                f"YouTube video '{clean_id}' was not found or is inaccessible."
            )

        item = items[0]
        snippet = item.get("snippet") or {}
        status = item.get("status") or {}
        owner_channel_id = str(snippet.get("channelId") or "").strip()
        if owner_channel_id != verified_channel.channel_id:
            raise YouTubeChannelMismatchError(
                f"YouTube video '{clean_id}' belongs to channel {owner_channel_id!r}, "
                f"not verified channel {verified_channel.channel_id!r}."
            )

        return VideoStatusInfo(
            video_id=str(item.get("id") or clean_id).strip(),
            channel_id=owner_channel_id,
            title=str(snippet.get("title") or "").strip(),
            privacy_status=str(status.get("privacyStatus") or "").strip(),
            upload_status=str(status.get("uploadStatus") or "").strip(),
            published_at=str(snippet.get("publishedAt") or "").strip(),
        )
