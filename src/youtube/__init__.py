"""YouTube Data API v3 authentication and channel verification package."""

from src.youtube.auth import (
    DEFAULT_CLIENT_SECRET_PATH,
    DEFAULT_TOKEN_PATH,
    EXPECTED_CHANNEL_ID,
    YOUTUBE_SCOPES,
    YouTubeAuthError,
    YouTubeChannelMismatchError,
    authenticate,
)
from src.youtube.client import ChannelInfo, VideoStatusInfo, YouTubeClient
from src.youtube.metadata import (
    YouTubeMetadata,
    YouTubeMetadataError,
    edit_youtube_metadata,
    generate_youtube_metadata,
    validate_youtube_metadata,
)
from src.youtube.uploader import (
    CHUNK_SIZE_BYTES,
    YouTubeDuplicateUploadError,
    YouTubeUncertainUploadError,
    YouTubeUploadError,
    YouTubeUploader,
    YouTubeUploadResult,
)

__all__ = [
    "CHUNK_SIZE_BYTES",
    "ChannelInfo",
    "VideoStatusInfo",
    "DEFAULT_CLIENT_SECRET_PATH",
    "DEFAULT_TOKEN_PATH",
    "EXPECTED_CHANNEL_ID",
    "YOUTUBE_SCOPES",
    "YouTubeAuthError",
    "YouTubeChannelMismatchError",
    "YouTubeClient",
    "YouTubeDuplicateUploadError",
    "YouTubeMetadata",
    "YouTubeMetadataError",
    "YouTubeUncertainUploadError",
    "YouTubeUploadError",
    "YouTubeUploadResult",
    "YouTubeUploader",
    "authenticate",
    "edit_youtube_metadata",
    "generate_youtube_metadata",
    "validate_youtube_metadata",
]
