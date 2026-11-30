# Copyright (C) 2026 Antoni Kucharski
"""Smoke test for the Streamlit app."""

from __future__ import annotations

import io
import re
import time
import wave
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Protocol, Self, override

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from music_genre_classification.classifiers import registry
from music_genre_classification.jamendo import (
    UNREACHABLE,
    Album,
    AlbumPage,
    AlbumQuery,
    Artist,
    JamendoError,
    JamendoUser,
    PageRequest,
    Playlist,
    Track,
    TrackMark,
    TrackPage,
    TrackQuery,
    TrackRelation,
)
from music_genre_classification.jamendo_auth import (
    AccessToken,
    Account,
    LoginStore,
    OAuthSettings,
    new_state,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

pytestmark = pytest.mark.usefixtures("_no_jamendo_login")

APP_PATH = Path(__file__).parents[1] / "src" / "music_genre_classification" / "app.py"
APP_TIMEOUT_SECONDS = 30
SECRET = "test-secret"
ACCOUNT_KEY = "jamendo_account"
COOKIE_READER_KEY = "jamendo-login-cookie"
TABS_KEY = "main-tabs"
AUDIO_URL = "https://prod-1.storage.jamendo.com/?trackid=1&format=mp32"
DOWNLOAD_URL = "https://prod-1.storage.jamendo.com/download/track/1/mp32/"
SEND_LABEL = "Send to analysis"
OPEN_UPLOAD_LABEL = "Open in the Upload tab"
SENT_FILE = "Artist - Page one.mp3"


def test_app_runs_without_errors() -> None:
    """The app script executes without raising."""
    at = _app().run()
    assert not at.exception
    assert at.title[0].value == "Music Genre Classification"
    assert len(at.file_uploader) == 1


def test_app_accepts_an_audio_file() -> None:
    """Uploading an audio file shows the file name."""
    at = _app().run()
    at.file_uploader[0].set_value(("clip.wav", b"RIFF", "audio/wav"))
    at.run()

    assert not at.exception
    assert at.caption[0].value == "clip.wav"


@dataclass
class _Browser:
    """The server's login store and the login cookie the browser sends when the page loads."""

    store: LoginStore
    cookie: str | None = None


@pytest.fixture
def browser(monkeypatch: pytest.MonkeyPatch) -> _Browser:
    """Give each test an empty login store and a browser without a login cookie.

    Returns:
        The store and cookie the app sees.
    """
    state = _Browser(LoginStore())
    monkeypatch.setattr("music_genre_classification.account_view._login_store", lambda: state.store)
    monkeypatch.setattr(
        "music_genre_classification.account_view._sent_login_id", lambda: state.cookie
    )
    return state


@pytest.fixture
def _no_jamendo_login(monkeypatch: pytest.MonkeyPatch, browser: _Browser) -> None:
    """Start every test without Jamendo login settings, with fresh fakes and no saved login."""
    assert browser.cookie is None
    # Reading the developer's secrets.toml would also copy its values into the environment.
    monkeypatch.setattr("music_genre_classification.account_view._secret", lambda _name: None)
    monkeypatch.delenv("JAMENDO_CLIENT_SECRET", raising=False)
    monkeypatch.delenv("JAMENDO_REDIRECT_URI", raising=False)
    _FakeJamendo.queries = []
    _FakeJamendo.calls = []
    _FakeOAuth.exchanged = []
    _FakeOAuth.refreshed = []


@pytest.fixture
def jamendo(monkeypatch: pytest.MonkeyPatch, _no_jamendo_login: None) -> None:
    """Configure Jamendo login and replace the API clients with fakes."""
    monkeypatch.setenv("JAMENDO_CLIENT_ID", "test-client")
    monkeypatch.setenv("JAMENDO_CLIENT_SECRET", SECRET)
    monkeypatch.setattr("music_genre_classification.jamendo.JamendoClient", _FakeJamendo)
    monkeypatch.setattr("music_genre_classification.jamendo_auth.JamendoOAuth", _FakeOAuth)


@pytest.fixture
def fake_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Register a trained model that always predicts jazz."""
    monkeypatch.setitem(registry.CLASSIFIERS, "fake", _FakeClassifier)
    monkeypatch.setitem(registry.MODEL_SUFFIXES, "fake", ".bin")
    monkeypatch.setattr(registry, "available_models", lambda *_args: ["fake"])


@pytest.mark.usefixtures("fake_model")
def test_analyze_classifies_an_uploaded_file() -> None:
    """Analyzing a valid upload shows the predicted genre and the segment count."""
    at = _app().run()
    at.file_uploader[0].set_value(("clip.wav", _wav_bytes(seconds=7), "audio/wav"))
    at.run()
    _clickable(at.button, "Analyze").click().run()

    assert not at.exception
    assert not at.error
    assert at.metric[0].label == "Predicted genre"
    assert at.metric[0].value == "Jazz"
    assert any("2 segments" in item.value for item in at.caption)


@pytest.mark.usefixtures("fake_model")
def test_heatmap_offers_time_steps_that_fit_the_track() -> None:
    """A 40 s track gets time steps up to 30 s, starting with one column per segment."""
    at = _app().run()
    at.file_uploader[0].set_value(("clip.wav", _wav_bytes(seconds=40), "audio/wav"))
    at.run()
    _clickable(at.button, "Analyze").click().run()

    steps = next(box for box in at.selectbox if box.label == "Time step")

    assert not at.exception
    assert steps.options == ["Every segment", "10 s", "30 s"]
    assert steps.index == 0


@pytest.mark.usefixtures("fake_model")
def test_analyze_reports_undecodable_uploads() -> None:
    """Analyzing a broken upload shows an error instead of crashing."""
    at = _app().run()
    at.file_uploader[0].set_value(("clip.wav", b"RIFF", "audio/wav"))
    at.run()
    _clickable(at.button, "Analyze").click().run()

    assert not at.exception
    assert at.error[0].value == "Could not read this audio file."


def test_analyze_warns_when_no_model_is_trained(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without trained models the app explains how to get one."""
    monkeypatch.setattr(registry, "available_models", lambda *_args: [])
    at = _app().run()
    at.file_uploader[0].set_value(("clip.wav", _wav_bytes(seconds=7), "audio/wav"))
    at.run()
    _clickable(at.button, "Analyze").click().run()

    assert not at.exception
    assert any("make train-svm" in item.value for item in at.sidebar.warning)
    assert any("make train-svm" in item.value for item in at.warning)


def test_jamendo_explains_a_missing_client_id(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a client id, the Jamendo tab explains how to set one."""
    monkeypatch.delenv("JAMENDO_CLIENT_ID", raising=False)
    at = _app()
    at.secrets["JAMENDO_CLIENT_ID"] = ""  # hides a local .streamlit/secrets.toml
    at.run()
    assert not at.exception
    assert any("JAMENDO_CLIENT_ID" in item.value for item in at.info)


def test_jamendo_search_plays_and_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    """A search shows the track, a download, and the next page."""
    _FakeJamendo.queries = []
    monkeypatch.setenv("JAMENDO_CLIENT_ID", "test-client")
    monkeypatch.setattr("music_genre_classification.jamendo.JamendoClient", _FakeJamendo)

    at = _app().run()
    _labeled(at.text_input, "Search").set_value("jazz")
    _clickable(at.button, "Search").click().run()

    assert not at.exception
    assert _FakeJamendo.queries[0].text.text == "jazz"
    assert any(item.value == "Page one" for item in at.text)
    assert len(at.download_button) == 1
    assert at.download_button[0].label == "Download"

    _clickable(at.button, "Next page").click().run()
    assert not at.exception
    assert _FakeJamendo.queries[-1].page.offset == _FakeJamendo.queries[0].page.limit
    assert any(item.value == "Page two" for item in at.text)


def _wav_bytes(*, seconds: int) -> bytes:
    rate = 22050
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes(b"\x10\x20" * rate * seconds)
    return buffer.getvalue()


@pytest.mark.usefixtures("fake_model")
def test_jamendo_track_is_analyzed_like_an_upload(monkeypatch: pytest.MonkeyPatch) -> None:
    """A track sent from Jamendo opens in the Upload tab and is compared with its tags there."""
    at = _searched_app(monkeypatch, _FakeJamendo)
    at.session_state[TABS_KEY] = "Jamendo tracks"
    _clickable(at.button, SEND_LABEL).click().run()

    assert not at.exception
    assert not at.error
    assert any(item.value == SENT_FILE for item in at.caption)
    assert not any(item.label == SEND_LABEL for item in at.button)

    _clickable(at.button, OPEN_UPLOAD_LABEL).click().run()

    assert not at.exception
    assert at.session_state[TABS_KEY] == "Upload"

    _clickable(at.button, "Analyze").click().run()

    assert not at.exception
    assert not at.error
    assert at.metric[0].value == "Jazz"
    assert any("2 segments" in item.value for item in at.caption)
    assert any("Jamendo tags: jazz" in item.value for item in at.success)


def test_sent_track_and_upload_replace_each_other(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sending a track clears the uploaded file, and a new upload replaces the sent track."""
    at = _searched_app(monkeypatch, _FakeJamendo)
    at.file_uploader[0].set_value(("clip.wav", _wav_bytes(seconds=7), "audio/wav"))
    at.run()
    assert at.session_state[_uploader_key(at)] is not None

    _clickable(at.button, SEND_LABEL).click().run()

    captions = [item.value for item in at.caption]
    assert not at.exception
    assert at.session_state[_uploader_key(at)] is None
    assert SENT_FILE in captions
    assert "clip.wav" not in captions

    at.file_uploader[0].set_value(("other.wav", _wav_bytes(seconds=7), "audio/wav"))
    at.run()

    captions = [item.value for item in at.caption]
    assert not at.exception
    assert "other.wav" in captions
    assert SENT_FILE not in captions
    assert any(item.label == SEND_LABEL for item in at.button)
    assert not any(item.label == OPEN_UPLOAD_LABEL for item in at.button)


@pytest.mark.usefixtures("fake_model")
def test_analysis_stays_until_other_audio_replaces_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reruns such as switching tabs keep the analysis; sending a track clears it."""
    at = _searched_app(monkeypatch, _FakeJamendo)
    at.file_uploader[0].set_value(("clip.wav", _wav_bytes(seconds=7), "audio/wav"))
    at.run()
    _clickable(at.button, "Analyze").click().run()
    at.session_state[TABS_KEY] = "Jamendo tracks"
    at.run()

    assert not at.exception
    assert at.metric[0].value == "Jazz"

    _clickable(at.button, SEND_LABEL).click().run()

    assert not at.exception
    assert not at.metric


def test_send_reports_an_unreachable_jamendo(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed fetch shows the error on the track and leaves the Upload tab empty."""
    at = _searched_app(monkeypatch, _UnreachableJamendo)
    _clickable(at.button, SEND_LABEL).click().run()

    assert not at.exception
    assert at.error[0].value == "Could not reach Jamendo."
    assert not any(item.label == "Analyze" for item in at.button)


def test_search_explains_results_taken_from_albums(monkeypatch: pytest.MonkeyPatch) -> None:
    """When tracks come from albums, the search says so and names the filters it left out."""
    at = _searched_app(monkeypatch, _AlbumFallbackJamendo)

    assert not at.exception
    assert any("one track per album" in item.value for item in at.warning)
    assert any(item.value == "Not applied: Genres, Speed." for item in at.caption)
    assert any(item.value == "Page one" for item in at.text)


def _searched_app(monkeypatch: pytest.MonkeyPatch, client: type[_FakeJamendo]) -> AppTest:
    """Start the app with a fake Jamendo client and search for jazz.

    Returns:
        The app showing one page of results.
    """
    _FakeJamendo.queries = []
    monkeypatch.setenv("JAMENDO_CLIENT_ID", "test-client")
    monkeypatch.setattr("music_genre_classification.jamendo.JamendoClient", client)
    at = _app().run()
    _labeled(at.text_input, "Search").set_value("jazz")
    _clickable(at.button, "Search").click().run()
    return at


def _uploader_key(at: AppTest) -> str:
    """Return the key of the file picker, whose session state value is the picked file.

    Returns:
        The widget key.
    """
    key = at.file_uploader[0].key
    assert key is not None
    return key


@pytest.mark.usefixtures("jamendo")
def test_login_link_starts_oauth_in_a_new_tab() -> None:
    """With a client secret, the sidebar opens Jamendo's authorization page in a new tab."""
    at = _app().run()

    link = next(item.value for item in at.sidebar.html if "oauth/authorize" in item.value)
    assert not at.exception
    assert 'target="_blank"' in link
    assert "window.open(link.href" in link
    assert "client_id=test-client&amp;" in link
    assert "scope=music" in link
    assert "state=" in link


@pytest.mark.usefixtures("jamendo")
def test_oauth_redirect_logs_the_user_in() -> None:
    """Coming back from Jamendo with a valid state exchanges the code and shows the user."""
    at = _app()
    at.query_params["code"] = "the-code"
    at.query_params["state"] = new_state(SECRET, time.time())
    at.run()

    assert not at.exception
    assert _FakeOAuth.exchanged == ["the-code"]
    assert any(item.value == "Logged in as Listener" for item in at.sidebar.text)
    account = at.session_state[ACCOUNT_KEY]
    assert isinstance(account, Account)
    assert account.token.access_token == "fresh-access"
    assert _FakeJamendo.calls == [("current_user", "fresh-access")]


@pytest.mark.usefixtures("jamendo")
def test_oauth_redirect_with_a_forged_state_is_refused() -> None:
    """A state this app did not sign never reaches the token endpoint."""
    at = _app()
    at.query_params["code"] = "stolen-code"
    at.query_params["state"] = "1.2.3"
    at.run()

    assert not at.exception
    assert _FakeOAuth.exchanged == []
    assert any("expired or was not issued" in item.value for item in at.sidebar.error)
    assert ACCOUNT_KEY not in at.session_state


@pytest.mark.usefixtures("jamendo")
def test_cancelled_login_is_reported() -> None:
    """When the user declines on Jamendo, the app says so instead of logging in."""
    at = _app()
    at.query_params["error"] = "access_denied"
    at.run()

    assert not at.exception
    assert any("cancelled" in item.value for item in at.sidebar.error)


@pytest.mark.usefixtures("jamendo")
def test_expiring_tokens_are_refreshed() -> None:
    """An access token about to expire is renewed before anything uses it."""
    at = _app()
    at.session_state[ACCOUNT_KEY] = _account(expires_at=time.time() + 10)
    at.run()

    assert not at.exception
    assert _FakeOAuth.refreshed == ["old-refresh"]
    assert at.session_state[ACCOUNT_KEY].token.access_token == "renewed-access"


@pytest.mark.usefixtures("jamendo")
def test_log_out_forgets_the_account() -> None:
    """Logging out removes the account and offers the login link again."""
    at = _app()
    at.session_state[ACCOUNT_KEY] = _account()
    at.run()
    _clickable(at.sidebar.button, "Log out").click().run()

    assert not at.exception
    assert ACCOUNT_KEY not in at.session_state
    assert any("oauth/authorize" in item.value for item in at.sidebar.html)


@pytest.mark.usefixtures("jamendo")
def test_login_survives_a_page_reload(browser: _Browser) -> None:
    """A login sets a cookie, and a reloaded page with that cookie is still logged in."""
    login_id = _log_in_through_jamendo()
    assert browser.store.load(login_id, time.time()) is not None

    browser.cookie = login_id
    reloaded = _app().run()

    assert not reloaded.exception
    assert _FakeOAuth.exchanged == ["the-code"]
    assert any(item.value == "Logged in as Listener" for item in reloaded.sidebar.text)
    assert reloaded.session_state[ACCOUNT_KEY].token.access_token == "fresh-access"


@pytest.mark.usefixtures("jamendo")
def test_login_survives_a_reload_when_only_the_page_sees_the_cookie(browser: _Browser) -> None:
    """Behind a proxy that drops cookies, the page reports the cookie and the login carries on."""
    login_id = _log_in_through_jamendo()
    assert browser.cookie is None

    reloaded = _app()
    reloaded.session_state[COOKIE_READER_KEY] = {"login_id": login_id}
    reloaded.run()

    assert not reloaded.exception
    assert any(item.value == "Logged in as Listener" for item in reloaded.sidebar.text)


@pytest.mark.usefixtures("jamendo")
def test_log_out_ends_the_login_for_reloaded_pages(browser: _Browser) -> None:
    """Logging out deletes the cookie and the saved login, so an old cookie stops working."""
    login_id = _log_in_through_jamendo()
    browser.cookie = login_id
    at = _app().run()
    _clickable(at.sidebar.button, "Log out").click().run()

    assert not at.exception
    assert browser.store.load(login_id, time.time()) is None
    assert any("jamendo_login=; Path=/; Max-Age=0" in item.value for item in at.sidebar.html)

    reloaded = _app().run()

    assert not reloaded.exception
    assert ACCOUNT_KEY not in reloaded.session_state
    assert any("oauth/authorize" in item.value for item in reloaded.sidebar.html)


@pytest.mark.usefixtures("jamendo")
def test_refreshed_tokens_are_shared_with_other_tabs(browser: _Browser) -> None:
    """A tab that refreshes the tokens saves them, so other tabs use the new ones."""
    browser.cookie = browser.store.save(_account(expires_at=time.time() + 10), time.time())
    first_tab = _app().run()
    second_tab = _app().run()

    assert not first_tab.exception
    assert not second_tab.exception
    assert _FakeOAuth.refreshed == ["old-refresh"]
    assert second_tab.session_state[ACCOUNT_KEY].token.access_token == "renewed-access"


@pytest.mark.usefixtures("jamendo")
def test_a_refresh_lost_to_another_tab_uses_that_tabs_tokens(
    browser: _Browser, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When another tab used the refresh token first, its new tokens are taken over."""
    browser.cookie = browser.store.save(_account(expires_at=time.time() + 10), time.time())
    login_id = browser.cookie

    def refresh_after_another_tab(_self: _FakeOAuth, _token: AccessToken, now: float) -> None:
        fresh = AccessToken("other-tab-access", "other-tab-refresh", now + 7200, "music")
        browser.store.update(login_id, replace(_account(), token=fresh))
        raise JamendoError(UNREACHABLE)

    monkeypatch.setattr(_FakeOAuth, "refresh", refresh_after_another_tab)
    at = _app().run()

    assert not at.exception
    assert not at.sidebar.warning
    assert at.session_state[ACCOUNT_KEY].token.access_token == "other-tab-access"


@pytest.mark.usefixtures("jamendo")
def test_a_failed_refresh_ends_the_saved_login(
    browser: _Browser, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When Jamendo refuses the refresh, the user is logged out everywhere."""
    browser.cookie = browser.store.save(_account(expires_at=time.time() + 10), time.time())

    def refuse(_self: _FakeOAuth, _token: AccessToken, _now: float) -> None:
        raise JamendoError(UNREACHABLE)

    monkeypatch.setattr(_FakeOAuth, "refresh", refuse)
    at = _app().run()

    assert not at.exception
    assert any("session expired" in item.value for item in at.sidebar.warning)
    assert browser.store.load(browser.cookie, time.time()) is None
    assert ACCOUNT_KEY not in at.session_state


@pytest.mark.usefixtures("jamendo")
def test_log_out_in_one_tab_logs_out_the_others(browser: _Browser) -> None:
    """Tabs sharing a login all end it when one of them logs out."""
    browser.cookie = browser.store.save(_account(), time.time())
    first_tab = _app().run()
    second_tab = _app().run()
    _clickable(first_tab.sidebar.button, "Log out").click().run()
    second_tab.run()

    assert not second_tab.exception
    assert ACCOUNT_KEY not in second_tab.session_state
    assert any("oauth/authorize" in item.value for item in second_tab.sidebar.html)


def _log_in_through_jamendo() -> str:
    """Come back from Jamendo with a valid code and return the login id set in the cookie.

    Returns:
        The login id.
    """
    at = _app()
    at.query_params["code"] = "the-code"
    at.query_params["state"] = new_state(SECRET, time.time())
    at.run()
    assert not at.exception
    scripts = [item.value for item in at.sidebar.html]
    found = re.search(r"jamendo_login=([\w-]+); Path=/; Max-Age=\d+; SameSite=Lax", scripts[0])
    assert found is not None
    assert 'postMessage("logged-in")' in scripts[0]
    return found.group(1)


@pytest.mark.usefixtures("jamendo")
def test_my_jamendo_asks_for_a_login() -> None:
    """The library tab explains that it needs a Jamendo login."""
    at = _app()
    at.session_state[TABS_KEY] = "My Jamendo"
    at.run()

    assert not at.exception
    assert any("Log in with Jamendo" in item.value for item in at.info)


@pytest.mark.usefixtures("jamendo")
def test_my_jamendo_recommends_tracks_and_saves_favorites() -> None:
    """Recommendations start from the user's favorites, and a track can be favorited."""
    at = _app()
    at.session_state[ACCOUNT_KEY] = _account()
    at.session_state[TABS_KEY] = "My Jamendo"
    at.run()

    assert not at.exception
    assert ("user_tracks", "access", "favorite", "like") in _FakeJamendo.calls
    assert ("recommend", "1") in _FakeJamendo.calls
    assert any(item.value == "Recommended" for item in at.text)

    _clickable(at.button, "Add to favorites").click().run()
    assert not at.exception
    assert ("mark", "access", "3", "favorite") in _FakeJamendo.calls
    assert any("favorites" in item.value for item in at.success)


@pytest.mark.usefixtures("jamendo")
def test_my_jamendo_lists_artists_albums_and_playlists() -> None:
    """The library views show new releases, saved albums, and playlists with their tracks."""
    at = _app()
    at.session_state[ACCOUNT_KEY] = _account()
    at.session_state[TABS_KEY] = "My Jamendo"
    at.session_state["library-view"] = "Artists"
    at.run()

    assert not at.exception
    releases = _FakeJamendo.queries[-1]
    assert releases.artist_ids == ("7",)
    assert releases.page.order == "releasedate_desc"

    at.session_state["library-view"] = "Albums"
    at.run()
    assert any(item.value == "Night drive" for item in at.text)

    at.session_state["library-view"] = "Playlists"
    at.run()
    assert any(item.value == "Road trip" for item in at.text)
    _labeled_toggle(at, "Show tracks").set_value(True).run()
    assert not at.exception
    assert ("playlist_tracks", "4") in _FakeJamendo.calls
    assert any(item.value == "Album opener" for item in at.text)


@pytest.mark.usefixtures("jamendo")
def test_album_search_opens_album_tracks() -> None:
    """Searching albums lists them, and an album's tracks can be shown and saved."""
    at = _app()
    at.session_state[ACCOUNT_KEY] = _account()
    at.session_state[TABS_KEY] = "Jamendo albums"
    at.run()
    _labeled(at.text_input, "Album").set_value("night")
    _clickable(at.button, "Search albums").click().run()

    assert not at.exception
    assert ("albums", "night") in _FakeJamendo.calls
    assert any(item.value == "Night drive" for item in at.text)

    _labeled_toggle(at, "Show tracks").set_value(True).run()
    assert ("album_tracks", "368084") in _FakeJamendo.calls
    assert any(item.value == "Album opener" for item in at.text)

    _clickable(at.button, "Save to my albums").click().run()
    assert ("save_album", "access", "368084") in _FakeJamendo.calls


@pytest.mark.usefixtures("jamendo")
def test_similar_tracks_can_be_shown_for_a_result() -> None:
    """The similar-tracks toggle lists Jamendo's neighbours of a track, fetched once."""
    at = _app().run()
    _labeled(at.text_input, "Search").set_value("jazz")
    _clickable(at.button, "Search").click().run()
    _labeled_toggle(at, "Similar tracks").set_value(True).run()
    at.run()

    assert not at.exception
    assert _FakeJamendo.calls.count(("similar", "1")) == 1
    assert any(item.value == "Like 1" for item in at.text)


@pytest.mark.usefixtures("jamendo")
def test_search_can_be_limited_to_followed_artists() -> None:
    """Logged-in users can restrict a track search to the artists they follow."""
    at = _app()
    at.session_state[ACCOUNT_KEY] = _account()
    at.run()
    _labeled(at.text_input, "Search").set_value("jazz")
    next(box for box in at.checkbox if box.label == "Only artists I follow").check()
    _clickable(at.button, "Search").click().run()

    assert not at.exception
    assert _FakeJamendo.queries[-1].artist_ids == ("7",)


class _FakeClassifier:
    """Classifier that predicts the second genre for every segment."""

    name: ClassVar[str] = "fake"
    genres: ClassVar[tuple[str, ...]] = ("blues", "jazz")

    @classmethod
    def load(cls, _path: Path) -> Self:
        """Return a new fake classifier.

        Returns:
            The classifier.
        """
        return cls()

    def predict_proba(  # ruff: ignore[no-self-use]
        self, features: np.ndarray
    ) -> np.ndarray:
        """Predict jazz with high probability for every segment.

        Returns:
            One row of probabilities per segment.
        """
        return np.tile([0.2, 0.8], (len(features), 1))


class _FakeJamendo:
    """Stand-in client that records requests and returns canned Jamendo data."""

    queries: ClassVar[list[TrackQuery]] = []
    calls: ClassVar[list[tuple[str, ...]]] = []

    def __init__(self, _client_id: str) -> None:
        """Accept the client id the app passes in."""

    def __enter__(self) -> Self:
        """Return this fake client."""
        return self

    def __exit__(self, *_exc: object) -> None:
        """Close the fake client."""

    def download(self, _url: str) -> bytes:  # ruff: ignore[no-self-use]
        """Return a seven second recording.

        Returns:
            The bytes of a wav file.
        """
        return _wav_bytes(seconds=7)

    def search_tracks(self, query: TrackQuery) -> TrackPage:
        """Record the query and return a single fake track.

        Returns:
            One page containing the fake track.
        """
        type(self).queries.append(query)
        name = "Page one" if query.page.offset == 0 else "Page two"
        return TrackPage(
            tracks=(_sample_track(name),),
            total=30,
            offset=query.page.offset,
            limit=query.page.limit,
        )

    def similar_tracks(self, track_id: str, page: PageRequest) -> TrackPage:
        """Record the request and return one similar track.

        Returns:
            One page with a track named after the seed.
        """
        type(self).calls.append(("similar", track_id))
        return TrackPage((_sample_track(f"Like {track_id}", "2"),), 1, 0, page.limit)

    def recommend(
        self,
        seeds: tuple[Track, ...],
        _page: PageRequest,
        _exclude: frozenset[str] = frozenset(),
    ) -> tuple[Track, ...]:
        """Record the seeds and return one recommendation.

        Returns:
            The recommended track.
        """
        type(self).calls.append(("recommend", *(seed.id for seed in seeds)))
        return (_sample_track("Recommended", "3"),)

    def search_albums(self, query: AlbumQuery) -> AlbumPage:
        """Record the query and return one album.

        Returns:
            One page with the sample album.
        """
        type(self).calls.append(("albums", query.name))
        return AlbumPage((_sample_album(),), 1, query.offset, query.limit)

    def album_tracks(self, album_id: str, _audio_format: str) -> tuple[Track, ...]:
        """Record the album and return its only track.

        Returns:
            The album's track.
        """
        type(self).calls.append(("album_tracks", album_id))
        return (_sample_track("Album opener", "5"),)

    def playlist_tracks(self, playlist_id: str, _audio_format: str) -> tuple[Track, ...]:
        """Record the playlist and return its only track.

        Returns:
            The playlist's track.
        """
        type(self).calls.append(("playlist_tracks", playlist_id))
        return (_sample_track("Album opener", "5"),)

    def user_playlists(self, user_id: str) -> tuple[Playlist, ...]:
        """Record the user and return one playlist.

        Returns:
            The user's playlist.
        """
        type(self).calls.append(("user_playlists", user_id))
        return (Playlist(id="4", name="Road trip", user_name="listener"),)

    def current_user(self, access_token: str) -> JamendoUser:
        """Record the token and return the sample user.

        Returns:
            The logged-in user.
        """
        type(self).calls.append(("current_user", access_token))
        return JamendoUser(id="972174", name="listener", display_name="Listener")

    def user_tracks(
        self,
        access_token: str,
        relations: tuple[TrackRelation, ...],
        _page: PageRequest,
    ) -> tuple[Track, ...]:
        """Record the request and return one favorite.

        Returns:
            The user's favorite track.
        """
        type(self).calls.append(("user_tracks", access_token, *relations))
        return (_sample_track("Favorite song"),)

    def followed_artists(self, access_token: str) -> tuple[Artist, ...]:
        """Record the token and return one artist.

        Returns:
            The followed artist.
        """
        type(self).calls.append(("followed_artists", access_token))
        return (Artist(id="7", name="Artist"),)

    def saved_albums(self, access_token: str) -> tuple[Album, ...]:
        """Record the token and return the sample album.

        Returns:
            The saved album.
        """
        type(self).calls.append(("saved_albums", access_token))
        return (_sample_album(),)

    def mark_track(self, access_token: str, track_id: str, mark: TrackMark) -> None:
        """Record a favorite or like."""
        type(self).calls.append(("mark", access_token, track_id, mark))

    def follow_artist(self, access_token: str, artist_id: str) -> None:
        """Record a follow."""
        type(self).calls.append(("follow", access_token, artist_id))

    def save_album(self, access_token: str, album_id: str) -> None:
        """Record a saved album."""
        type(self).calls.append(("save_album", access_token, album_id))


class _FakeOAuth:
    """Stand-in token endpoint that records codes and refresh tokens."""

    exchanged: ClassVar[list[str]] = []
    refreshed: ClassVar[list[str]] = []

    def __init__(self, _settings: OAuthSettings) -> None:
        """Accept the credentials the app passes in."""

    def __enter__(self) -> Self:
        """Return this fake client."""
        return self

    def __exit__(self, *_exc: object) -> None:
        """Close the fake client."""

    def exchange_code(self, code: str, now: float) -> AccessToken:
        """Record the code and return fresh tokens.

        Returns:
            Tokens valid for two hours.
        """
        type(self).exchanged.append(code)
        return AccessToken("fresh-access", "fresh-refresh", now + 7200, "music")

    def refresh(self, token: AccessToken, now: float) -> AccessToken:
        """Record the refresh token and return renewed tokens.

        Returns:
            Tokens valid for two hours.
        """
        type(self).refreshed.append(token.refresh_token)
        return AccessToken("renewed-access", "renewed-refresh", now + 7200, "music")


class _UnreachableJamendo(_FakeJamendo):
    """Stand-in client whose downloads fail."""

    @override
    def download(self, _url: str) -> bytes:
        """Fail like a network error.

        Raises:
            JamendoError: Always.
        """
        raise JamendoError(UNREACHABLE)


class _AlbumFallbackJamendo(_FakeJamendo):
    """Stand-in client whose track search answers from albums."""

    @override
    def search_tracks(self, query: TrackQuery) -> TrackPage:
        """Return the fake page marked as built from albums.

        Returns:
            One page containing the fake track.
        """
        page = super().search_tracks(query)
        return replace(page, from_albums=True, skipped_filters=("Genres", "Speed"))


def _sample_track(name: str, track_id: str = "1") -> Track:
    return Track(
        id=track_id,
        name=name,
        artist_name="Artist",
        album_name="Album",
        duration=125,
        audio_url=AUDIO_URL,
        download_url=DOWNLOAD_URL,
        download_allowed=True,
        image_url="https://usercontent.jamendo.com?type=album&id=1",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        genres=("jazz",),
        artist_id="7",
    )


def _sample_album() -> Album:
    return Album(
        id="368084",
        name="Night drive",
        artist_name="Artist",
        artist_id="7",
        release_date="2021-05-01",
        image_url="https://usercontent.jamendo.com?type=album&id=368084",
    )


def _account(expires_at: float | None = None) -> Account:
    expiry = time.time() + 3600 if expires_at is None else expires_at
    return Account(
        user=JamendoUser(id="972174", name="listener", display_name="Listener"),
        token=AccessToken("access", "old-refresh", expiry, "music"),
    )


def _app() -> AppTest:
    return AppTest.from_file(str(APP_PATH), default_timeout=APP_TIMEOUT_SECONDS)


class _Field(Protocol):
    """Text input fields the search test fills in."""

    label: str

    def set_value(self, value: str) -> object:
        """Set the field value."""


class _Runnable(Protocol):
    """A control that can rerun the Streamlit script."""

    def run(self, *, timeout: float | None = None) -> object:
        """Execute the script."""


class _Clickable(Protocol):
    """Buttons the search test presses."""

    label: str

    def click(self) -> _Runnable:
        """Press the button."""


def _labeled(items: Iterable[_Field], label: str) -> _Field:
    return next(item for item in items if item.label == label)


def _clickable(items: Iterable[_Clickable], label: str) -> _Clickable:
    return next(item for item in items if item.label == label)


class _Toggle(Protocol):
    """Toggles the tests switch on."""

    label: str

    def set_value(self, value: bool) -> _Runnable:  # ruff: ignore[boolean-type-hint-positional-argument]
        """Set the toggle state."""


def _labeled_toggle(at: AppTest, label: str) -> _Toggle:
    toggles: Iterable[_Toggle] = at.toggle
    return next(item for item in toggles if item.label == label)
