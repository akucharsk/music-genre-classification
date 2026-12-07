# Copyright (C) 2026 Antoni Kucharski
"""Tests for the Jamendo host check."""

from __future__ import annotations

import pytest

from music_genre_classification.jamendo.urls import is_jamendo_url
from tests.jamendo.samples import AUDIO_URL, DOWNLOAD_URL, IMAGE_URL


@pytest.mark.parametrize(
    ("url", "allowed"),
    [
        (AUDIO_URL, True),
        (DOWNLOAD_URL, True),
        (IMAGE_URL, True),
        ("https://api.jamendo.com/v3.0/tracks/", True),
        ("https://jamendo.com/track/1", True),
        ("https://JAMENDO.com./track/1", True),
        ("http://prod-1.storage.jamendo.com/file", False),
        ("https://jamendo.com.evil.test/file", False),
        ("https://notjamendo.com/file", False),
        ("", False),
    ],
)
def test_is_jamendo_url(url: str, *, allowed: bool) -> None:
    """Only https URLs on Jamendo hosts are accepted."""
    assert is_jamendo_url(url) is allowed
