# Copyright (C) 2026 Antoni Kucharski
"""Stand-ins for the model, the Jamendo API, and the browser that the app tests run against."""

from __future__ import annotations

import io
import time
import wave
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, ClassVar, Self, override

import numpy as np

from music_genre_classification.jamendo.accounts import Account
from music_genre_classification.jamendo.errors import UNREACHABLE, JamendoError
from music_genre_classification.jamendo.models import (
    Album,
    AlbumPage,
    Artist,
    JamendoUser,
    Playlist,
    Track,
    TrackPage,
)
from music_genre_classification.jamendo.oauth import AccessToken

if TYPE_CHECKING:
    from pathlib import Path

    from music_genre_classification.jamendo.accounts import LoginStore
    from music_genre_classification.jamendo.oauth import OAuthSettings
    from music_genre_classification.jamendo.queries import (
        AlbumQuery,
        PageRequest,
        TrackMark,
        TrackQuery,
        TrackRelation,
    )

SECRET = "test-secret"
AUDIO_URL = "https://prod-1.storage.jamendo.com/?trackid=1&format=mp32"
DOWNLOAD_URL = "https://prod-1.storage.jamendo.com/download/track/1/mp32/"
_SAMPLE_RATE = 22050


@dataclass
class Browser:
    """The server's login store and the login cookie the browser sends when the page loads.

    Attributes:
        store: Logins kept on the server.
        cookie: Login id the browser sends, or None for no cookie.
    """

    store: LoginStore
    cookie: str | None = None


class FakeClassifier:
    """Classifier that predicts the second genre, jazz, for every segment."""

    name: ClassVar[str] = "fake"
    file_suffix: ClassVar[str] = ".bin"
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


class FakeJamendo:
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

    @classmethod
    def reset(cls) -> None:
        """Forget the requests of earlier tests."""
        cls.queries = []
        cls.calls = []

    def download(self, _url: str) -> bytes:  # ruff: ignore[no-self-use]
        """Return a seven second recording.

        Returns:
            The bytes of a wav file.
        """
        return wav_bytes(seconds=7)

    def search_tracks(self, query: TrackQuery) -> TrackPage:
        """Record the query and return a single fake track.

        Returns:
            One page containing the fake track.
        """
        type(self).queries.append(query)
        name = "Page one" if query.page.offset == 0 else "Page two"
        return TrackPage(
            tracks=(sample_track(name),),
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
        return TrackPage((sample_track(f"Like {track_id}", "2"),), 1, 0, page.limit)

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
        return (sample_track("Recommended", "3"),)

    def search_albums(self, query: AlbumQuery) -> AlbumPage:
        """Record the query and return one album.

        Returns:
            One page with the sample album.
        """
        type(self).calls.append(("albums", query.name))
        return AlbumPage((sample_album(),), 1, query.offset, query.limit)

    def album_tracks(self, album_id: str, _audio_format: str) -> tuple[Track, ...]:
        """Record the album and return its only track.

        Returns:
            The album's track.
        """
        type(self).calls.append(("album_tracks", album_id))
        return (sample_track("Album opener", "5"),)

    def playlist_tracks(self, playlist_id: str, _audio_format: str) -> tuple[Track, ...]:
        """Record the playlist and return its only track.

        Returns:
            The playlist's track.
        """
        type(self).calls.append(("playlist_tracks", playlist_id))
        return (sample_track("Album opener", "5"),)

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
        return (sample_track("Favorite song"),)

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
        return (sample_album(),)

    def mark_track(self, access_token: str, track_id: str, mark: TrackMark) -> None:
        """Record a favorite or like."""
        type(self).calls.append(("mark", access_token, track_id, mark))

    def follow_artist(self, access_token: str, artist_id: str) -> None:
        """Record a follow."""
        type(self).calls.append(("follow", access_token, artist_id))

    def save_album(self, access_token: str, album_id: str) -> None:
        """Record a saved album."""
        type(self).calls.append(("save_album", access_token, album_id))


class UnreachableJamendo(FakeJamendo):
    """Stand-in client whose downloads fail."""

    @override
    def download(self, _url: str) -> bytes:
        """Fail like a network error.

        Raises:
            JamendoError: Always.
        """
        raise JamendoError(UNREACHABLE)


class AlbumFallbackJamendo(FakeJamendo):
    """Stand-in client whose track search answers from albums."""

    @override
    def search_tracks(self, query: TrackQuery) -> TrackPage:
        """Return the fake page marked as built from albums.

        Returns:
            One page containing the fake track.
        """
        page = super().search_tracks(query)
        return replace(page, from_albums=True, skipped_filters=("Genres", "Speed"))


class FakeOAuth:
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

    @classmethod
    def reset(cls) -> None:
        """Forget the grants of earlier tests."""
        cls.exchanged = []
        cls.refreshed = []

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


def sample_track(name: str, track_id: str = "1") -> Track:
    """Build a playable, downloadable jazz track by artist 7.

    Args:
        name: Track title.
        track_id: Jamendo track id.

    Returns:
        The track.
    """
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


def sample_album() -> Album:
    """Build the album the fake client finds and saves.

    Returns:
        The album.
    """
    return Album(
        id="368084",
        name="Night drive",
        artist_name="Artist",
        artist_id="7",
        release_date="2021-05-01",
        image_url="https://usercontent.jamendo.com?type=album&id=368084",
    )


def sample_account(expires_at: float | None = None) -> Account:
    """Build a logged-in user.

    Args:
        expires_at: Unix time at which the access token expires; in an hour when omitted.

    Returns:
        The account, with the access token "access" and the refresh token "old-refresh".
    """
    expiry = time.time() + 3600 if expires_at is None else expires_at
    return Account(
        user=JamendoUser(id="972174", name="listener", display_name="Listener"),
        token=AccessToken("access", "old-refresh", expiry, "music"),
    )


def wav_bytes(*, seconds: int) -> bytes:
    """Build a mono WAV recording of a constant tone.

    Args:
        seconds: Length of the recording.

    Returns:
        The bytes of the WAV file.
    """
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(_SAMPLE_RATE)
        file.writeframes(b"\x10\x20" * _SAMPLE_RATE * seconds)
    return buffer.getvalue()
