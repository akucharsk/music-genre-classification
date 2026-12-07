# Copyright (C) 2026 Antoni Kucharski
"""Jamendo's API root, and the check that keeps requests and media on Jamendo hosts."""

from __future__ import annotations

from urllib.parse import urlsplit

API_ROOT = "https://api.jamendo.com/v3.0"
_JAMENDO_HOST = "jamendo.com"
_JAMENDO_HOST_SUFFIX = f".{_JAMENDO_HOST}"


def is_jamendo_url(url: str) -> bool:
    """Return whether a URL is an https resource on a Jamendo host.

    Args:
        url: URL to check.

    Returns:
        True for https URLs on jamendo.com or its subdomains.
    """
    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.hostname is None:
        return False
    host = parsed.hostname.lower().rstrip(".")
    return host == _JAMENDO_HOST or host.endswith(_JAMENDO_HOST_SUFFIX)
