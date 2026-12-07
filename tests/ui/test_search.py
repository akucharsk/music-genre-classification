# Copyright (C) 2026 Antoni Kucharski
"""App tests of the Jamendo search tabs and of sending tracks to the Upload tab."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tests.ui.apptest import ACCOUNT_KEY, TABS_KEY, app, clickable, labeled, labeled_toggle
from tests.ui.fakes import (
    AlbumFallbackJamendo,
    FakeJamendo,
    UnreachableJamendo,
    sample_account,
    wav_bytes,
)

if TYPE_CHECKING:
    from streamlit.testing.v1 import AppTest

pytestmark = pytest.mark.usefixtures("_no_jamendo_login")

SEND_LABEL = "Send to analysis"
OPEN_UPLOAD_LABEL = "Open in the Upload tab"
SENT_FILE = "Artist - Page one.mp3"


def test_jamendo_explains_a_missing_client_id(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a client id, the Jamendo tab explains how to set one."""
    monkeypatch.delenv("JAMENDO_CLIENT_ID", raising=False)
    at = app()
    at.secrets["JAMENDO_CLIENT_ID"] = ""  # hides a local .streamlit/secrets.toml
    at.run()

    assert not at.exception
    assert any("JAMENDO_CLIENT_ID" in item.value for item in at.info)


@pytest.mark.usefixtures("_jamendo_client")
def test_jamendo_search_plays_and_pages() -> None:
    """A search shows the track, a download, and the next page."""
    at = _search_for_jazz()

    assert not at.exception
    assert FakeJamendo.queries[0].text.text == "jazz"
    assert any(item.value == "Page one" for item in at.text)
    assert len(at.download_button) == 1
    assert at.download_button[0].label == "Download"

    clickable(at.button, "Next page").click().run()

    assert not at.exception
    assert FakeJamendo.queries[-1].page.offset == FakeJamendo.queries[0].page.limit
    assert any(item.value == "Page two" for item in at.text)


@pytest.mark.usefixtures("_jamendo_client", "fake_model")
def test_jamendo_track_is_analyzed_like_an_upload() -> None:
    """A track sent from Jamendo opens in the Upload tab and is compared with its tags there."""
    at = _search_for_jazz()
    at.session_state[TABS_KEY] = "Jamendo tracks"
    clickable(at.button, SEND_LABEL).click().run()

    assert not at.exception
    assert not at.error
    assert any(item.value == SENT_FILE for item in at.caption)
    assert not any(item.label == SEND_LABEL for item in at.button)

    clickable(at.button, OPEN_UPLOAD_LABEL).click().run()

    assert not at.exception
    assert at.session_state[TABS_KEY] == "Upload"

    clickable(at.button, "Analyze").click().run()

    assert not at.exception
    assert not at.error
    assert at.metric[0].value == "Jazz"
    assert any("2 segments" in item.value for item in at.caption)
    assert any("Jamendo tags: jazz" in item.value for item in at.success)


@pytest.mark.usefixtures("_jamendo_client")
def test_sent_track_and_upload_replace_each_other() -> None:
    """Sending a track clears the uploaded file, and a new upload replaces the sent track."""
    at = _search_for_jazz()
    at.file_uploader[0].set_value(("clip.wav", wav_bytes(seconds=7), "audio/wav"))
    at.run()
    assert at.session_state[_uploader_key(at)] is not None

    clickable(at.button, SEND_LABEL).click().run()

    captions = [item.value for item in at.caption]
    assert not at.exception
    assert at.session_state[_uploader_key(at)] is None
    assert SENT_FILE in captions
    assert "clip.wav" not in captions

    at.file_uploader[0].set_value(("other.wav", wav_bytes(seconds=7), "audio/wav"))
    at.run()

    captions = [item.value for item in at.caption]
    assert not at.exception
    assert "other.wav" in captions
    assert SENT_FILE not in captions
    assert any(item.label == SEND_LABEL for item in at.button)
    assert not any(item.label == OPEN_UPLOAD_LABEL for item in at.button)


@pytest.mark.usefixtures("_jamendo_client", "fake_model")
def test_analysis_stays_until_other_audio_replaces_it() -> None:
    """Reruns such as switching tabs keep the analysis; sending a track clears it."""
    at = _search_for_jazz()
    at.file_uploader[0].set_value(("clip.wav", wav_bytes(seconds=7), "audio/wav"))
    at.run()
    clickable(at.button, "Analyze").click().run()
    at.session_state[TABS_KEY] = "Jamendo tracks"
    at.run()

    assert not at.exception
    assert at.metric[0].value == "Jazz"

    clickable(at.button, SEND_LABEL).click().run()

    assert not at.exception
    assert not at.metric


@pytest.mark.usefixtures("_jamendo_client")
def test_send_reports_an_unreachable_jamendo(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed fetch shows the error on the track and leaves the Upload tab empty."""
    monkeypatch.setattr(
        "music_genre_classification.jamendo.client.JamendoClient", UnreachableJamendo
    )
    at = _search_for_jazz()
    clickable(at.button, SEND_LABEL).click().run()

    assert not at.exception
    assert at.error[0].value == "Could not reach Jamendo."
    assert not any(item.label == "Analyze" for item in at.button)


@pytest.mark.usefixtures("_jamendo_client")
def test_search_explains_results_taken_from_albums(monkeypatch: pytest.MonkeyPatch) -> None:
    """When tracks come from albums, the search says so and names the filters it left out."""
    monkeypatch.setattr(
        "music_genre_classification.jamendo.client.JamendoClient", AlbumFallbackJamendo
    )
    at = _search_for_jazz()

    assert not at.exception
    assert any("one track per album" in item.value for item in at.warning)
    assert any(item.value == "Not applied: Genres, Speed." for item in at.caption)
    assert any(item.value == "Page one" for item in at.text)


@pytest.mark.usefixtures("jamendo")
def test_album_search_opens_album_tracks() -> None:
    """Searching albums lists them, and an album's tracks can be shown and saved."""
    at = app()
    at.session_state[ACCOUNT_KEY] = sample_account()
    at.session_state[TABS_KEY] = "Jamendo albums"
    at.run()
    labeled(at.text_input, "Album").set_value("night")
    clickable(at.button, "Search albums").click().run()

    assert not at.exception
    assert ("albums", "night") in FakeJamendo.calls
    assert any(item.value == "Night drive" for item in at.text)

    labeled_toggle(at, "Show tracks").set_value(True).run()

    assert ("album_tracks", "368084") in FakeJamendo.calls
    assert any(item.value == "Album opener" for item in at.text)

    clickable(at.button, "Save to my albums").click().run()

    assert ("save_album", "access", "368084") in FakeJamendo.calls


@pytest.mark.usefixtures("jamendo")
def test_similar_tracks_can_be_shown_for_a_result() -> None:
    """The similar-tracks toggle lists Jamendo's neighbors of a track, fetched once."""
    at = _search_for_jazz()
    labeled_toggle(at, "Similar tracks").set_value(True).run()
    at.run()

    assert not at.exception
    assert FakeJamendo.calls.count(("similar", "1")) == 1
    assert any(item.value == "Like 1" for item in at.text)


@pytest.mark.usefixtures("jamendo")
def test_search_can_be_limited_to_followed_artists() -> None:
    """Logged-in users can restrict a track search to the artists they follow."""
    at = app()
    at.session_state[ACCOUNT_KEY] = sample_account()
    at.run()
    labeled(at.text_input, "Search").set_value("jazz")
    next(box for box in at.checkbox if box.label == "Only artists I follow").check()
    clickable(at.button, "Search").click().run()

    assert not at.exception
    assert FakeJamendo.queries[-1].artist_ids == ("7",)


def _search_for_jazz() -> AppTest:
    """Start the app and search Jamendo for jazz.

    Returns:
        The app showing the first page of results.
    """
    at = app().run()
    labeled(at.text_input, "Search").set_value("jazz")
    clickable(at.button, "Search").click().run()
    return at


def _uploader_key(at: AppTest) -> str:
    """Return the key of the file picker, whose session state value is the picked file.

    Returns:
        The widget key.
    """
    key = at.file_uploader[0].key
    assert key is not None
    return key
