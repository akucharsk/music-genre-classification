# Copyright (C) 2026 Antoni Kucharski
"""Tests for the Jamendo data model."""

from __future__ import annotations

from music_genre_classification.jamendo.models import JamendoUser
from tests.jamendo.samples import sample_track


def test_download_is_unavailable_without_permission() -> None:
    """A track cannot be downloaded when the artist or the URL disallows it."""
    assert sample_track().can_download
    assert not sample_track(download_allowed=False, download_url="").can_download
    assert not sample_track(download_allowed=True, download_url="").can_download


def test_users_are_shown_by_display_name() -> None:
    """A user's label is their display name, falling back to the login name."""
    assert JamendoUser(id="1", name="listener", display_name="Listener").label == "Listener"
    assert JamendoUser(id="1", name="listener").label == "listener"
