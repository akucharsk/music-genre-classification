# Copyright (C) 2026 Antoni Kucharski
"""App tests of the My Jamendo tab."""

from __future__ import annotations

import pytest

from tests.ui.apptest import ACCOUNT_KEY, TABS_KEY, app, clickable, labeled_toggle
from tests.ui.fakes import FakeJamendo, sample_account

pytestmark = pytest.mark.usefixtures("jamendo")

LIBRARY_TAB = "My Jamendo"
VIEW_KEY = "library-view"


def test_my_jamendo_asks_for_a_login() -> None:
    """The library tab explains that it needs a Jamendo login."""
    at = app()
    at.session_state[TABS_KEY] = LIBRARY_TAB
    at.run()

    assert not at.exception
    assert any("Log in with Jamendo" in item.value for item in at.info)


def test_my_jamendo_recommends_tracks_and_saves_favorites() -> None:
    """Recommendations start from the user's favorites, and a track can be favorited."""
    at = app()
    at.session_state[ACCOUNT_KEY] = sample_account()
    at.session_state[TABS_KEY] = LIBRARY_TAB
    at.run()

    assert not at.exception
    assert ("user_tracks", "access", "favorite", "like") in FakeJamendo.calls
    assert ("recommend", "1") in FakeJamendo.calls
    assert any(item.value == "Recommended" for item in at.text)

    clickable(at.button, "Add to favorites").click().run()

    assert not at.exception
    assert ("mark", "access", "3", "favorite") in FakeJamendo.calls
    assert any("favorites" in item.value for item in at.success)


def test_my_jamendo_lists_artists_albums_and_playlists() -> None:
    """The library views show new releases, saved albums, and playlists with their tracks."""
    at = app()
    at.session_state[ACCOUNT_KEY] = sample_account()
    at.session_state[TABS_KEY] = LIBRARY_TAB
    at.session_state[VIEW_KEY] = "Artists"
    at.run()

    assert not at.exception
    releases = FakeJamendo.queries[-1]
    assert releases.artist_ids == ("7",)
    assert releases.page.order == "releasedate_desc"

    at.session_state[VIEW_KEY] = "Albums"
    at.run()

    assert any(item.value == "Night drive" for item in at.text)

    at.session_state[VIEW_KEY] = "Playlists"
    at.run()

    assert any(item.value == "Road trip" for item in at.text)

    labeled_toggle(at, "Show tracks").set_value(True).run()

    assert not at.exception
    assert ("playlist_tracks", "4") in FakeJamendo.calls
    assert any(item.value == "Album opener" for item in at.text)
