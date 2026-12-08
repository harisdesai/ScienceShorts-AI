"""Manual smoke test for YouTube Desktop OAuth authentication and channel verification."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.youtube import YouTubeAuthError, YouTubeClient  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Authenticate with YouTube Data API v3 and print verified channel name and ID."
    )
    parser.add_argument(
        "--reauth",
        action="store_true",
        help="Force a fresh Desktop OAuth flow instead of reusing cached tokens.",
    )
    args = parser.parse_args()

    try:
        client = YouTubeClient(force_reauth=args.reauth)
        channel = client.verify_channel()
    except YouTubeAuthError as exc:
        print(f"Authentication failed: {exc}", file=sys.stderr)
        return 1

    print(f"Channel Name: {channel.title}")
    print(f"Channel ID: {channel.channel_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
