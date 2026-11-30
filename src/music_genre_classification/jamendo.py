# Copyright (C) 2026 Antoni Kucharski
"""Jamendo API client for tracks, albums, playlists, and a logged-in user's library."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from itertools import zip_longest
from typing import TYPE_CHECKING, Literal, Self
from urllib.parse import urlsplit

import httpx

from music_genre_classification.jamendo_json import (
    read_flag,
    read_int,
    read_list,
    read_object,
    read_text,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

API_ROOT = "https://api.jamendo.com/v3.0"
_JAMENDO_HOST = "jamendo.com"
_JAMENDO_HOST_SUFFIX = ".jamendo.com"

_DEFAULT_PAGE_SIZE = 10
_MIN_PAGE_SIZE = 1
_MAX_PAGE_SIZE = 200
_MIN_OFFSET = 0
_MIN_DURATION_SECONDS = 0
MAX_DURATION_SECONDS = 7200
_COVER_IMAGE_SIZE = 200
_LANGUAGE_CODE_LENGTH = 2
REQUEST_TIMEOUT_SECONDS = 60.0
_MAX_FILENAME_STEM = 80
MAX_RECOMMENDATION_SEEDS = 5
MAX_ARTIST_FILTER = 50

_SUCCESS_STATUS = "success"
_RESPONSE_FORMAT = "json"
_TRACK_TYPES = "single albumtrack"
_FULL_COUNT = "true"
_FEATURED_FLAG = "1"
_INCLUDE_MUSICINFO = "musicinfo"
_TAG_MODE_ALL = "all"
_FILENAME_FALLBACK = "track"
_LIBRARY_ORDER = "updatedate_desc"
_POSITION_ORDER = "track_position"
_PROBE_ORDER = "popularity_total"
_FALLBACK_ALBUM_ORDER = "popularity_total"
_VALUE_SEPARATOR = " "

_MISSING_CLIENT_ID = "Jamendo client id is missing."
_NOT_LOGGED_IN = "You are not logged in to Jamendo."
_UNSUPPORTED_FORMAT = "Unsupported audio format."
_UNSUPPORTED_ORDER = "Unsupported sort order."
_UNSUPPORTED_FILTER = "Unsupported search filter."
_UNSUPPORTED_ACTION = "Unsupported Jamendo action."
_INVALID_PAGE = "Page size or offset is invalid."
_INVALID_DURATION = "Duration range is invalid."
_INVALID_LANGUAGE = "Lyrics language must be a two-letter code."
_INVALID_ID = "Jamendo ids must be numbers."
_REQUEST_FAILED = "Jamendo request failed."
_INVALID_JSON = "Jamendo returned invalid JSON."
_INVALID_RESPONSE = "Jamendo returned an unexpected response."
_MISSING_USER = "Jamendo did not return the logged-in user."
UNREACHABLE = "Could not reach Jamendo."
UNEXPECTED_HOST = "Refusing a URL that is not on Jamendo."
_WRITE_NOT_ALLOWED = (
    "Jamendo refused to let this app change your account: it did not accept the app's "
    "client id for write requests. The app owner should check at devportal.jamendo.com "
    "that this client id has the Read & Write plan, or ask Jamendo (api@jamendo.com)."
)
# Jamendo's error code for a client id it does not accept. Write endpoints answer with it
# before looking at the access token when the client id may not write.
_CLIENT_NOT_AUTHORIZED_CODE = 5

type TagMode = Literal["all", "any"]
type VocalInstrumental = Literal["vocal", "instrumental"]
type AcousticElectric = Literal["acoustic", "electric"]
type Gender = Literal["male", "female"]
type Speed = Literal["verylow", "low", "medium", "high", "veryhigh"]
type AudioFormat = Literal["mp31", "mp32", "ogg", "flac"]
type TrackRelation = Literal["favorite", "like", "review"]
type TrackMark = Literal["favorite", "like"]

_TAG_MODE_VALUES = frozenset({_TAG_MODE_ALL, "any"})
_VOCAL_VALUES = frozenset({"vocal", "instrumental"})
_ACOUSTIC_VALUES = frozenset({"acoustic", "electric"})
_GENDER_VALUES = frozenset({"male", "female"})
_SPEED_VALUES = frozenset({"verylow", "low", "medium", "high", "veryhigh"})
_TRACK_RELATIONS = frozenset({"favorite", "like", "review"})
_TRACK_MARKS = frozenset({"favorite", "like"})
_ORDERS = frozenset(
    {
        "relevance",
        "popularity_total",
        "listens_total",
        "downloads_total",
        "releasedate_desc",
        "duration_desc",
        "name",
    },
)
_ALBUM_ORDERS = frozenset(
    {
        "popularity_total",
        "popularity_month",
        "popularity_week",
        "releasedate_desc",
        "name",
        "artist_name",
    },
)
# Album sort orders closest to track sort orders, for the album-based fallback search; the
# other track orders fall back to _FALLBACK_ALBUM_ORDER.
_FALLBACK_ALBUM_ORDERS = {"releasedate_desc": "releasedate_desc", "name": "name"}
_TAG_SEPARATORS = frozenset("+ \t")
_UNSAFE_FILENAME_CHARACTERS = frozenset('<>:"/\\|?*')
_AUDIO_FORMAT_DETAILS: dict[str, tuple[str, str]] = {
    "mp31": ("mp3", "audio/mpeg"),
    "mp32": ("mp3", "audio/mpeg"),
    "ogg": ("ogg", "audio/ogg"),
    "flac": ("flac", "audio/flac"),
}
# Album tracks leave out what they share with their album; these fill it in (track key: album key).
_ALBUM_TRACK_DEFAULTS = {
    "artist_name": "artist_name",
    "artist_id": "artist_id",
    "album_name": "name",
    "album_id": "id",
    "image": "image",
}


class JamendoError(Exception):
    """A Jamendo request could not be completed."""


@dataclass(frozen=True, slots=True)
class TextFilters:
    """Free-text, artist, language, and genre filters.

    Attributes:
        text: Free-text search over track, artist, album, and tag names.
        artist: Artist name to match.
        language: Two-letter lyrics language code, or None for any.
        tags: Genre tags to match.
        tag_mode: Whether a track must match all tags or any of them.
    """

    text: str = ""
    artist: str = ""
    language: str | None = None
    tags: tuple[str, ...] = ()
    tag_mode: TagMode = "all"


@dataclass(frozen=True, slots=True)
class SoundFilters:
    """Timbre and performance filters.

    Attributes:
        vocal_instrumental: Restrict to vocal or instrumental tracks, or None for any.
        acoustic_electric: Restrict to acoustic or electric tracks, or None for any.
        gender: Restrict to male or female vocals, or None for any.
        speeds: Tempo classes to match; empty for any.
    """

    vocal_instrumental: VocalInstrumental | None = None
    acoustic_electric: AcousticElectric | None = None
    gender: Gender | None = None
    speeds: tuple[Speed, ...] = ()


@dataclass(frozen=True, slots=True)
class RangeFilters:
    """Featured flag and duration window, in seconds.

    Attributes:
        featured: Whether to return only featured tracks.
        duration_min: Minimum duration in seconds, or None for no lower bound.
        duration_max: Maximum duration in seconds, or None for no upper bound.
    """

    featured: bool = False
    duration_min: int | None = None
    duration_max: int | None = None


@dataclass(frozen=True, slots=True)
class PageRequest:
    """Sort order, audio format, and result window.

    Attributes:
        order: Jamendo sort order.
        audio_format: Audio format used for streaming and downloads.
        limit: Maximum number of tracks on the page.
        offset: Index of the first track on the page.
    """

    order: str = "relevance"
    audio_format: AudioFormat = "mp32"
    limit: int = _DEFAULT_PAGE_SIZE
    offset: int = _MIN_OFFSET


@dataclass(frozen=True, slots=True)
class TrackQuery:
    """A paginated Jamendo track search.

    Attributes:
        text: Text, artist, language, and genre filters.
        sound: Timbre and performance filters.
        span: Featured flag and duration window.
        page: Sort order, audio format, and result window.
        artist_ids: Only return tracks by these Jamendo artist ids; empty for any artist.
    """

    text: TextFilters = field(default_factory=TextFilters)
    sound: SoundFilters = field(default_factory=SoundFilters)
    span: RangeFilters = field(default_factory=RangeFilters)
    page: PageRequest = field(default_factory=PageRequest)
    artist_ids: tuple[str, ...] = ()

    def page_at(self, offset: int) -> TrackQuery:
        """Return a copy of this query starting at another offset.

        Args:
            offset: Index of the first track of the new page.

        Returns:
            A query identical to this one except for the page offset.
        """
        return replace(self, page=replace(self.page, offset=offset))

    def to_params(self, client_id: str) -> dict[str, str]:
        """Build the query parameters for the tracks endpoint.

        Args:
            client_id: Jamendo client id to send with the request.

        Returns:
            Query parameters for the tracks endpoint.
        """
        params = _page_params(client_id, self.page)
        _apply_text(params, self.text)
        _apply_sound(params, self.sound)
        _apply_span(params, self.span)
        if self.artist_ids:
            params["artist_id"] = _VALUE_SEPARATOR.join(self.artist_ids)
        return params


@dataclass(frozen=True, slots=True)
class AlbumQuery:
    """A paginated Jamendo album search.

    Attributes:
        name: Text to look for in album names.
        artist: Artist name to match.
        order: Jamendo album sort order.
        limit: Maximum number of albums on the page.
        offset: Index of the first album on the page.
        artist_ids: Only return albums by these Jamendo artist ids; empty for any artist.
    """

    name: str = ""
    artist: str = ""
    order: str = "popularity_total"
    limit: int = _DEFAULT_PAGE_SIZE
    offset: int = _MIN_OFFSET
    artist_ids: tuple[str, ...] = ()

    def page_at(self, offset: int) -> AlbumQuery:
        """Return a copy of this query starting at another offset.

        Args:
            offset: Index of the first album of the new page.

        Returns:
            A query identical to this one except for the offset.
        """
        return replace(self, offset=offset)

    def to_params(self, client_id: str) -> dict[str, str]:
        """Build the query parameters for the albums endpoint.

        Args:
            client_id: Jamendo client id to send with the request.

        Returns:
            Query parameters for the albums endpoint.
        """
        params = {
            "client_id": client_id,
            "format": _RESPONSE_FORMAT,
            "limit": str(self.limit),
            "offset": str(self.offset),
            "fullcount": _FULL_COUNT,
            "imagesize": str(_COVER_IMAGE_SIZE),
            "order": self.order,
        }
        _assign(params, "namesearch", self.name)
        _assign(params, "artist_name", self.artist)
        if self.artist_ids:
            params["artist_id"] = _VALUE_SEPARATOR.join(self.artist_ids)
        return params


@dataclass(frozen=True, slots=True)
class Track:
    """A Jamendo track that can be played or downloaded.

    Attributes:
        id: Jamendo track id.
        name: Track title.
        artist_name: Name of the artist.
        album_name: Album title, empty when unknown.
        duration: Length in seconds.
        audio_url: Streaming URL.
        download_url: Download URL, empty when unavailable.
        download_allowed: Whether the artist allows downloading.
        image_url: Cover image URL, empty when unavailable.
        license_url: Creative Commons license URL, empty when unknown.
        genres: Genre tags of the track.
        artist_id: Jamendo artist id, empty when unknown.
        album_id: Jamendo album id, empty when unknown or for singles.
    """

    id: str
    name: str
    artist_name: str
    album_name: str
    duration: int
    audio_url: str
    download_url: str
    download_allowed: bool
    image_url: str
    license_url: str
    genres: tuple[str, ...] = ()
    artist_id: str = ""
    album_id: str = ""

    @property
    def can_download(self) -> bool:
        """Whether the artist allows this track to be downloaded.

        Returns:
            True when downloading is allowed and a download URL exists.
        """
        return self.download_allowed and bool(self.download_url)


@dataclass(frozen=True, slots=True)
class TrackPage:
    """One page of Jamendo search results.

    Attributes:
        tracks: Tracks on this page.
        total: Number of tracks matching the whole search; the number of matching albums when
            the page comes from albums.
        offset: Index of the first track on this page.
        limit: Maximum number of tracks per page.
        from_albums: Whether Jamendo's track search returned nothing and the tracks were taken
            from matching albums instead, one per album.
        skipped_filters: Names of the filters the album-based search could not apply.
    """

    tracks: tuple[Track, ...]
    total: int
    offset: int
    limit: int
    from_albums: bool = False
    skipped_filters: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class TrackAudio:
    """The audio of a Jamendo track, fetched so it can be played and analyzed locally.

    Attributes:
        track: Track the audio belongs to.
        audio_format: Jamendo audio format code of the data.
        data: Raw bytes of the audio file.
    """

    track: Track
    audio_format: str
    data: bytes

    @property
    def file_name(self) -> str:
        """Safe file name made of the artist and title.

        Returns:
            The file name with the format's extension.
        """
        return download_filename(self.track, self.audio_format)

    @property
    def mime(self) -> str:
        """MIME type of the audio data.

        Returns:
            The MIME type of the audio format.
        """
        return audio_mime(self.audio_format)


@dataclass(frozen=True, slots=True)
class Album:
    """A Jamendo album.

    Attributes:
        id: Jamendo album id.
        name: Album title.
        artist_name: Name of the artist, empty when unknown.
        artist_id: Jamendo artist id, empty when unknown.
        release_date: Release date as ``yyyy-mm-dd``, empty when unknown.
        image_url: Cover image URL, empty when unavailable.
    """

    id: str
    name: str
    artist_name: str = ""
    artist_id: str = ""
    release_date: str = ""
    image_url: str = ""


@dataclass(frozen=True, slots=True)
class AlbumPage:
    """One page of Jamendo album search results.

    Attributes:
        albums: Albums on this page.
        total: Number of albums matching the whole search.
        offset: Index of the first album on this page.
        limit: Maximum number of albums per page.
    """

    albums: tuple[Album, ...]
    total: int
    offset: int
    limit: int


@dataclass(frozen=True, slots=True)
class Artist:
    """A Jamendo artist.

    Attributes:
        id: Jamendo artist id.
        name: Artist name.
        image_url: Picture URL, empty when unavailable.
    """

    id: str
    name: str
    image_url: str = ""


@dataclass(frozen=True, slots=True)
class Playlist:
    """A Jamendo playlist.

    Attributes:
        id: Jamendo playlist id.
        name: Playlist name.
        user_name: Name of the user who made it, empty when unknown.
        creation_date: Creation date as ``yyyy-mm-dd``, empty when unknown.
    """

    id: str
    name: str
    user_name: str = ""
    creation_date: str = ""


@dataclass(frozen=True, slots=True)
class JamendoUser:
    """A Jamendo user account.

    Attributes:
        id: Jamendo user id.
        name: Login name.
        display_name: Name shown on Jamendo, empty when unset.
        image_url: Avatar URL, empty when unavailable.
    """

    id: str
    name: str
    display_name: str = ""
    image_url: str = ""

    @property
    def label(self) -> str:
        """The name to show for this user.

        Returns:
            The display name, or the login name when there is none.
        """
        return self.display_name or self.name


class JamendoClient:
    """HTTP client for the Jamendo API."""

    def __init__(
        self,
        client_id: str,
        *,
        http: httpx.Client | None = None,
        base_url: str = API_ROOT,
    ) -> None:
        """Open a client for the given Jamendo client id.

        Args:
            client_id: Jamendo client id; surrounding whitespace is ignored.
            http: HTTP client to reuse; a new one is created and owned when omitted.
            base_url: Root URL of the Jamendo API.

        Raises:
            JamendoError: If the client id is blank.
        """
        stripped = client_id.strip()
        if not stripped:
            raise JamendoError(_MISSING_CLIENT_ID)
        self._client_id = stripped
        self._http = _new_http() if http is None else http
        self._owns_http = http is None
        self._base_url = base_url.rstrip("/")

    def close(self) -> None:
        """Close the HTTP client when this object created it."""
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> Self:
        """Return this client for use in a with-statement.

        Returns:
            This client.
        """
        return self

    def __exit__(self, *_exc: object) -> None:
        """Close the owned HTTP client.

        Args:
            *_exc: Exception details, ignored.
        """
        self.close()

    def search_tracks(self, query: TrackQuery) -> TrackPage:
        """Return one page of tracks matching a query.

        Jamendo's track search can fail by returning nothing for every filtered or sorted
        query, even a lookup by id, while its album endpoints keep working. When a search
        comes back empty and so does a search with no filters at all, the page is built from
        matching albums instead (see ``_tracks_from_albums``).

        Args:
            query: Search to run.

        Returns:
            The requested page of tracks.
        """
        _validate(query)
        headers, results = self._results("tracks", query.to_params(self._client_id))
        page = _track_page(headers, _parse_all(results, _try_parse_track), query.page)
        if page.tracks or page.total > 0 or self._track_search_works():
            return page
        return self._tracks_from_albums(query)

    def similar_tracks(self, track_id: str, page: PageRequest) -> TrackPage:
        """Return tracks that Jamendo considers similar to a track, most similar first.

        Args:
            track_id: Jamendo id of the track to find neighbours of.
            page: Audio format and result window; the sort order is ignored.

        Returns:
            The requested page of similar tracks.
        """
        _validate_page(page)
        params = _media_params(self._client_id, page.audio_format)
        params |= {
            "id": _checked_id(track_id),
            "limit": str(page.limit),
            "offset": str(page.offset),
            "imagesize": str(_COVER_IMAGE_SIZE),
            "include": _INCLUDE_MUSICINFO,
        }
        headers, results = self._results("tracks/similar", params)
        return _track_page(headers, _parse_all(results, _try_parse_track), page)

    def recommend(
        self,
        seeds: tuple[Track, ...],
        page: PageRequest,
        exclude: frozenset[str] = frozenset(),
    ) -> tuple[Track, ...]:
        """Mix the tracks similar to a few seed tracks into one list.

        The similar tracks of every seed are interleaved so that each seed contributes, and
        seeds, excluded ids, and repeats are dropped.

        Args:
            seeds: Tracks to start from; only the first few are used.
            page: Audio format and number of tracks to return.
            exclude: Ids of tracks to leave out, e.g. ones the user already knows.

        Returns:
            Up to ``page.limit`` recommended tracks.
        """
        chosen = seeds[:MAX_RECOMMENDATION_SEEDS]
        request = replace(page, offset=_MIN_OFFSET)
        batches = [self.similar_tracks(seed.id, request).tracks for seed in chosen]
        known = exclude | {seed.id for seed in chosen}
        return _interleave(batches, known, page.limit)

    def search_albums(self, query: AlbumQuery) -> AlbumPage:
        """Return one page of albums matching a query.

        Args:
            query: Search to run.

        Returns:
            The requested page of albums.
        """
        _validate_album_query(query)
        headers, results = self._results("albums", query.to_params(self._client_id))
        albums = _parse_all(results, _parse_album)
        return AlbumPage(
            albums=albums,
            total=_total(headers, len(albums)),
            offset=query.offset,
            limit=query.limit,
        )

    def album_tracks(self, album_id: str, audio_format: AudioFormat) -> tuple[Track, ...]:
        """Return the tracks of an album in album order.

        Args:
            album_id: Jamendo album id.
            audio_format: Audio format used for streaming and downloads.

        Returns:
            The album's tracks.
        """
        params = self._listing_params(album_id, audio_format)
        _headers, results = self._results("albums/tracks", params)
        return _album_tracks(results)

    def playlist_tracks(self, playlist_id: str, audio_format: AudioFormat) -> tuple[Track, ...]:
        """Return the tracks of a playlist in playlist order.

        Args:
            playlist_id: Jamendo playlist id.
            audio_format: Audio format used for streaming and downloads.

        Returns:
            The playlist's tracks.
        """
        params = self._listing_params(playlist_id, audio_format)
        _headers, results = self._results("playlists/tracks", params)
        return _parse_all(_nested_items(results, "tracks"), _try_parse_track)

    def user_playlists(self, user_id: str, limit: int = _MAX_PAGE_SIZE) -> tuple[Playlist, ...]:
        """Return the playlists a user made.

        Args:
            user_id: Jamendo user id.
            limit: Maximum number of playlists to return.

        Returns:
            The user's playlists.
        """
        params = self._account_params(None, limit)
        params["user_id"] = _checked_id(user_id)
        _headers, results = self._results("playlists", params)
        return _parse_all(results, _parse_playlist)

    def current_user(self, access_token: str) -> JamendoUser:
        """Return the user an access token belongs to.

        Args:
            access_token: OAuth access token of the user.

        Returns:
            The logged-in user.

        Raises:
            JamendoError: If Jamendo does not return a user.
        """
        params = self._account_params(access_token, _MIN_PAGE_SIZE)
        _headers, results = self._results("users", params)
        users = _parse_all(results, _parse_user)
        if not users:
            raise JamendoError(_MISSING_USER)
        return users[0]

    def user_tracks(
        self,
        access_token: str,
        relations: tuple[TrackRelation, ...],
        page: PageRequest,
    ) -> tuple[Track, ...]:
        """Return the tracks a user marked, most recently marked first.

        Args:
            access_token: OAuth access token of the user.
            relations: Marks to include (favorite, like, review); empty for all of them.
            page: Audio format and result window; the sort order is ignored.

        Returns:
            The user's marked tracks.

        Raises:
            JamendoError: If a relation is not supported.
        """
        _validate_page(page)
        if not all(relation in _TRACK_RELATIONS for relation in relations):
            raise JamendoError(_UNSUPPORTED_FILTER)
        params = self._account_params(access_token, page.limit)
        params |= _media_params(self._client_id, page.audio_format)
        params |= {
            "offset": str(page.offset),
            "order": _LIBRARY_ORDER,
            "track_type": _TRACK_TYPES,
            "album_imagesize": str(_COVER_IMAGE_SIZE),
        }
        if relations:
            params["relation"] = _VALUE_SEPARATOR.join(relations)
        _headers, results = self._results("users/tracks", params)
        return _parse_all(_nested_items(results, "tracks"), _try_parse_track)

    def followed_artists(
        self,
        access_token: str,
        limit: int = _MAX_PAGE_SIZE,
    ) -> tuple[Artist, ...]:
        """Return the artists a user is a fan of, most recently followed first.

        Args:
            access_token: OAuth access token of the user.
            limit: Maximum number of artists to return.

        Returns:
            The followed artists.
        """
        params = self._account_params(access_token, limit)
        params["order"] = _LIBRARY_ORDER
        _headers, results = self._results("users/artists", params)
        return _parse_all(_nested_items(results, "artists"), _parse_artist)

    def saved_albums(self, access_token: str, limit: int = _MAX_PAGE_SIZE) -> tuple[Album, ...]:
        """Return the albums a user added to "my albums", most recently added first.

        Args:
            access_token: OAuth access token of the user.
            limit: Maximum number of albums to return.

        Returns:
            The saved albums.
        """
        params = self._account_params(access_token, limit)
        params |= {"order": _LIBRARY_ORDER, "album_imagesize": str(_COVER_IMAGE_SIZE)}
        _headers, results = self._results("users/albums", params)
        return _parse_all(_nested_items(results, "albums"), _parse_album)

    def mark_track(self, access_token: str, track_id: str, mark: TrackMark) -> None:
        """Add a track to the user's favorites or likes.

        Args:
            access_token: OAuth access token of the user.
            track_id: Jamendo track id.
            mark: Whether to favorite or like the track.

        Raises:
            JamendoError: If the mark is not supported.
        """
        if mark not in _TRACK_MARKS:
            raise JamendoError(_UNSUPPORTED_ACTION)
        self._write(f"setuser/{mark}", access_token, {"track_id": _checked_id(track_id)})

    def follow_artist(self, access_token: str, artist_id: str) -> None:
        """Make the user a fan of an artist.

        Args:
            access_token: OAuth access token of the user.
            artist_id: Jamendo artist id.
        """
        self._write("setuser/fan", access_token, {"artist_id": _checked_id(artist_id)})

    def save_album(self, access_token: str, album_id: str) -> None:
        """Add an album to the user's "my albums".

        Args:
            access_token: OAuth access token of the user.
            album_id: Jamendo album id.
        """
        self._write("setuser/myalbum", access_token, {"album_id": _checked_id(album_id)})

    def download(self, url: str) -> bytes:
        """Download audio bytes from a Jamendo URL.

        Args:
            url: Jamendo media URL.

        Returns:
            The audio file contents.
        """
        return self._send("GET", url, params=None)

    def _track_search_works(self) -> bool:
        """Check whether Jamendo's track search finds anything at all.

        Returns:
            True when a search with no filters returns a track.
        """
        params = {
            "client_id": self._client_id,
            "format": _RESPONSE_FORMAT,
            "limit": str(_MIN_PAGE_SIZE),
            "order": _PROBE_ORDER,
        }
        _headers, results = self._results("tracks", params)
        return bool(results)

    def _tracks_from_albums(self, query: TrackQuery) -> TrackPage:
        """Answer a track search with one track from each matching album.

        The search text is matched against album names, and against artist names when no
        album matches. Pages of tracks map to pages of albums, so paging stays consistent.
        Genre, sound, language, and featured filters cannot be applied to albums.

        Args:
            query: Track search to answer.

        Returns:
            The page of tracks, marked as taken from albums.
        """
        albums = AlbumPage(albums=(), total=0, offset=query.page.offset, limit=query.page.limit)
        for album_query in _fallback_album_queries(query):
            albums = self.search_albums(album_query)
            if albums.total > 0 or albums.albums:
                break
        return TrackPage(
            tracks=self._first_fitting_tracks(albums.albums, query),
            total=albums.total,
            offset=query.page.offset,
            limit=query.page.limit,
            from_albums=True,
            skipped_filters=_skipped_filters(query),
        )

    def _first_fitting_tracks(
        self, albums: tuple[Album, ...], query: TrackQuery
    ) -> tuple[Track, ...]:
        """Pick the first track of each album that fits the query's duration window.

        Args:
            albums: Albums to pick from, in the order to show them.
            query: Track search whose audio format and duration window apply.

        Returns:
            At most one track per album, in album order.
        """
        if not albums:
            return ()
        params = _media_params(self._client_id, query.page.audio_format)
        params |= {
            "id": _VALUE_SEPARATOR.join(_checked_id(album.id) for album in albums),
            "order": _POSITION_ORDER,
            "imagesize": str(_COVER_IMAGE_SIZE),
            "limit": str(len(albums)),
        }
        _headers, results = self._results("albums/tracks", params)
        span = query.span
        picked: dict[str, Track] = {}
        for track in _album_tracks(results):
            if track.album_id not in picked and _duration_fits(
                track.duration, span.duration_min, span.duration_max
            ):
                picked[track.album_id] = track
        return tuple(picked[album.id] for album in albums if album.id in picked)

    def _listing_params(self, listing_id: str, audio_format: AudioFormat) -> dict[str, str]:
        """Build the parameters that list the tracks of one album or playlist.

        Args:
            listing_id: Jamendo album or playlist id.
            audio_format: Audio format used for streaming and downloads.

        Returns:
            Query parameters for an album or playlist tracks endpoint.

        Raises:
            JamendoError: If the audio format is not supported.
        """
        if audio_format not in _AUDIO_FORMAT_DETAILS:
            raise JamendoError(_UNSUPPORTED_FORMAT)
        params = _media_params(self._client_id, audio_format)
        params |= {
            "id": _checked_id(listing_id),
            "order": _POSITION_ORDER,
            "imagesize": str(_COVER_IMAGE_SIZE),
        }
        return params

    def _account_params(self, access_token: str | None, limit: int) -> dict[str, str]:
        """Build the parameters shared by requests about one user.

        Args:
            access_token: OAuth access token of the user, or None when not needed.
            limit: Maximum number of results.

        Returns:
            Query parameters with the client id, format, limit, and token.

        Raises:
            JamendoError: If the token is blank or the limit is out of range.
        """
        if not _MIN_PAGE_SIZE <= limit <= _MAX_PAGE_SIZE:
            raise JamendoError(_INVALID_PAGE)
        params = {"client_id": self._client_id, "format": _RESPONSE_FORMAT, "limit": str(limit)}
        if access_token is not None:
            params["access_token"] = _checked_token(access_token)
        return params

    def _results(
        self,
        path: str,
        params: Mapping[str, str],
    ) -> tuple[dict[str, object], list[object]]:
        """Call a read endpoint and return its headers and results.

        Args:
            path: Endpoint path below the API root, e.g. ``albums/tracks``.
            params: Query parameters.

        Returns:
            The ``headers`` object and the ``results`` array of the response.
        """
        payload = _decode(self._send("GET", self._url(path), params=params))
        headers = _as_dict(payload.get("headers"))
        _raise_for_status(headers)
        return headers, _as_list(payload.get("results"))

    def _write(self, path: str, access_token: str, fields: Mapping[str, str]) -> None:
        """Call a write endpoint on behalf of the user.

        Args:
            path: Endpoint path below the API root, e.g. ``setuser/like``.
            access_token: OAuth access token of the user.
            fields: Endpoint-specific form fields.

        Raises:
            JamendoError: If Jamendo refuses the change, e.g. on the read-only API plan.
        """
        data = {
            "client_id": self._client_id,
            "format": _RESPONSE_FORMAT,
            "access_token": _checked_token(access_token),
            **fields,
        }
        payload = _decode(self._send("POST", self._url(path), data=data))
        headers = _as_dict(payload.get("headers"))
        if headers.get("status") != _SUCCESS_STATUS and (
            read_int(headers.get("code")) == _CLIENT_NOT_AUTHORIZED_CODE
        ):
            raise JamendoError(_WRITE_NOT_ALLOWED)
        _raise_for_status(headers)

    def _url(self, path: str) -> str:
        """Return the URL of an endpoint.

        Args:
            path: Endpoint path below the API root.

        Returns:
            The endpoint URL with a trailing slash.
        """
        return f"{self._base_url}/{path}/"

    def _send(
        self,
        method: Literal["GET", "POST"],
        url: str,
        *,
        params: Mapping[str, str] | None = None,
        data: Mapping[str, str] | None = None,
    ) -> bytes:
        """Send a request to Jamendo and return the response body.

        POST requests carry the access token, so they never follow redirects.

        Args:
            method: HTTP method.
            url: Jamendo media or API URL.
            params: Query parameters to send, if any.
            data: Form fields to send, if any.

        Returns:
            The response body.

        Raises:
            JamendoError: If the URL or its redirect target is not on Jamendo, or the
                request fails.
        """
        if not is_jamendo_media_url(url):
            raise JamendoError(UNEXPECTED_HOST)
        try:
            response = self._http.request(
                method,
                url,
                params=params,
                data=data,
                follow_redirects=method == "GET",
            )
        except httpx.HTTPError as exc:
            raise JamendoError(UNREACHABLE) from exc
        if not is_jamendo_media_url(str(response.url)):
            raise JamendoError(UNEXPECTED_HOST)
        if not response.is_success:
            raise JamendoError(_failure_message(response.content))
        return response.content


def configured_value(*candidates: object) -> str | None:
    """Return the first non-empty string among setting candidates.

    Args:
        *candidates: Possible values, e.g. from the environment or secrets.

    Returns:
        The first non-blank candidate without surrounding whitespace, or None.
    """
    for candidate in candidates:
        if isinstance(candidate, str):
            stripped = candidate.strip()
            if stripped:
                return stripped
    return None


def download_audio(client_id: str, url: str) -> bytes:
    """Download a Jamendo track and return its bytes.

    Args:
        client_id: Jamendo client id.
        url: Jamendo media URL.

    Returns:
        The audio file contents.
    """
    with JamendoClient(client_id) as client:
        return client.download(url)


def download_track(client_id: str, track: Track, audio_format: str) -> TrackAudio:
    """Fetch the streamable audio of a track.

    The stream is used rather than the download file because every track has one, even when
    the artist disallows downloads.

    Args:
        client_id: Jamendo client id.
        track: Track to fetch.
        audio_format: Jamendo audio format code the track's stream URL was requested in.

    Returns:
        The track together with its audio.
    """
    _audio_details(audio_format)
    return TrackAudio(track, audio_format, download_audio(client_id, track.audio_url))


def download_filename(track: Track, audio_format: str) -> str:
    """Return a safe file name for a downloaded track.

    Args:
        track: Track being downloaded.
        audio_format: Jamendo audio format code.

    Returns:
        File name made of the artist and title with the format's extension.
    """
    extension, _mime = _audio_details(audio_format)
    return f"{_filename_stem(track)}.{extension}"


def audio_mime(audio_format: str) -> str:
    """Return the MIME type for a Jamendo audio format code.

    Args:
        audio_format: Jamendo audio format code.

    Returns:
        The MIME type of the format.
    """
    _extension, mime = _audio_details(audio_format)
    return mime


def is_jamendo_media_url(url: str) -> bool:
    """Return whether a URL is an https resource on a Jamendo host.

    Args:
        url: URL to check.

    Returns:
        True for https URLs on jamendo.com or its subdomains.
    """
    parsed = urlsplit(url)
    host = parsed.hostname
    if parsed.scheme != "https" or host is None:
        return False
    normalized = host.lower().rstrip(".")
    return normalized == _JAMENDO_HOST or normalized.endswith(_JAMENDO_HOST_SUFFIX)


def _new_http() -> httpx.Client:
    """Create the HTTP client used when none is supplied.

    Returns:
        A client with a timeout that follows redirects.
    """
    return httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS, follow_redirects=True)


def _media_params(client_id: str, audio_format: str) -> dict[str, str]:
    """Build the parameters shared by every request that returns tracks.

    Args:
        client_id: Jamendo client id.
        audio_format: Audio format used for streaming and downloads.

    Returns:
        Client id, response format, and audio format parameters.
    """
    return {
        "client_id": client_id,
        "format": _RESPONSE_FORMAT,
        "audioformat": audio_format,
        "audiodlformat": audio_format,
    }


def _page_params(client_id: str, page: PageRequest) -> dict[str, str]:
    """Build the query parameters shared by every track search.

    Args:
        client_id: Jamendo client id.
        page: Sort order, format, and result window.

    Returns:
        Base query parameters.
    """
    params = _media_params(client_id, page.audio_format)
    params |= {
        "limit": str(page.limit),
        "offset": str(page.offset),
        "fullcount": _FULL_COUNT,
        "imagesize": str(_COVER_IMAGE_SIZE),
        "include": _INCLUDE_MUSICINFO,
        "order": page.order,
        "type": _TRACK_TYPES,
    }
    return params


def _apply_text(params: dict[str, str], filters: TextFilters) -> None:
    """Add text, artist, language, and tag filters to the parameters.

    Args:
        params: Query parameters, modified in place.
        filters: Text filters to apply.
    """
    _assign(params, "search", filters.text)
    _assign(params, "artist_name", filters.artist)
    _assign(params, "lang", _language(filters.language))
    key = "tags" if filters.tag_mode == _TAG_MODE_ALL else "fuzzytags"
    _assign_joined(params, key, filters.tags)


def _apply_sound(params: dict[str, str], filters: SoundFilters) -> None:
    """Add timbre and performance filters to the parameters.

    Args:
        params: Query parameters, modified in place.
        filters: Sound filters to apply.
    """
    _assign(params, "vocalinstrumental", filters.vocal_instrumental)
    _assign(params, "acousticelectric", filters.acoustic_electric)
    _assign(params, "gender", filters.gender)
    _assign_joined(params, "speed", filters.speeds)


def _apply_span(params: dict[str, str], filters: RangeFilters) -> None:
    """Add the featured flag and duration window to the parameters.

    Args:
        params: Query parameters, modified in place.
        filters: Range filters to apply.
    """
    if filters.featured:
        params["featured"] = _FEATURED_FLAG
    duration = _duration_between(filters.duration_min, filters.duration_max)
    if duration is not None:
        params["durationbetween"] = duration


def _assign(params: dict[str, str], key: str, value: str | None) -> None:
    """Set a parameter when the value has non-blank text.

    Args:
        params: Query parameters, modified in place.
        key: Parameter name.
        value: Text to store after stripping whitespace, or None to skip.
    """
    if value is None:
        return
    stripped = value.strip()
    if stripped:
        params[key] = stripped


def _assign_joined(params: dict[str, str], key: str, values: tuple[str, ...]) -> None:
    """Set a parameter to the cleaned values joined with plus signs.

    Args:
        params: Query parameters, modified in place.
        key: Parameter name.
        values: Values to lowercase, strip, and join; blank ones are dropped.
    """
    cleaned = tuple(item.strip().lower() for item in values if item.strip())
    if cleaned:
        params[key] = "+".join(cleaned)


def _duration_between(minimum: int | None, maximum: int | None) -> str | None:
    """Format the duration window for the API.

    Args:
        minimum: Lower bound in seconds, or None.
        maximum: Upper bound in seconds, or None.

    Returns:
        A ``min_max`` string, or None when both bounds are missing.
    """
    if minimum is None and maximum is None:
        return None
    start = _MIN_DURATION_SECONDS if minimum is None else minimum
    end = MAX_DURATION_SECONDS if maximum is None else maximum
    return f"{start}_{end}"


def _language(value: str | None) -> str | None:
    """Normalize a language code.

    Args:
        value: Raw language code, or None.

    Returns:
        The stripped lowercase code, or None when it is missing or blank.
    """
    if value is None:
        return None
    stripped = value.strip().lower()
    if not stripped:
        return None
    return stripped


def _checked_id(value: str) -> str:
    """Require a numeric Jamendo id.

    Args:
        value: Raw id.

    Returns:
        The id without surrounding whitespace.

    Raises:
        JamendoError: If the id is not a number.
    """
    stripped = value.strip()
    if not (stripped.isascii() and stripped.isdigit()):
        raise JamendoError(_INVALID_ID)
    return stripped


def _checked_token(access_token: str) -> str:
    """Require a non-blank access token.

    Args:
        access_token: Raw OAuth access token.

    Returns:
        The token without surrounding whitespace.

    Raises:
        JamendoError: If the token is blank.
    """
    stripped = access_token.strip()
    if not stripped:
        raise JamendoError(_NOT_LOGGED_IN)
    return stripped


def _validate(query: TrackQuery) -> None:
    """Check that a query only uses supported values.

    Args:
        query: Query to check.

    Raises:
        JamendoError: If any part of the query is invalid.
    """
    message = _validation_error(query)
    if message is not None:
        raise JamendoError(message)


def _validate_page(page: PageRequest) -> None:
    """Check a result window and audio format.

    Args:
        page: Result window to check.

    Raises:
        JamendoError: If the window or the format is invalid.
    """
    if not _page_ok(page.limit, page.offset):
        raise JamendoError(_INVALID_PAGE)
    if page.audio_format not in _AUDIO_FORMAT_DETAILS:
        raise JamendoError(_UNSUPPORTED_FORMAT)


def _fallback_album_queries(query: TrackQuery) -> tuple[AlbumQuery, ...]:
    """Translate a track search into album searches, in the order to try them.

    Args:
        query: Track search to translate.

    Returns:
        A search by album name, followed by a search by artist name when the search text
        could also be an artist and no artist was given.
    """
    by_name = AlbumQuery(
        name=query.text.text,
        artist=query.text.artist,
        order=_FALLBACK_ALBUM_ORDERS.get(query.page.order, _FALLBACK_ALBUM_ORDER),
        limit=query.page.limit,
        offset=query.page.offset,
        artist_ids=query.artist_ids,
    )
    text = query.text.text.strip()
    if not text or query.text.artist.strip():
        return (by_name,)
    return by_name, replace(by_name, name="", artist=text)


def _skipped_filters(query: TrackQuery) -> tuple[str, ...]:
    """Name the filters of a track search that an album search cannot apply.

    Args:
        query: Track search.

    Returns:
        The names of the filters that are set but ignored, as the search form labels them.
    """
    checks = (
        ("Genres", bool(query.text.tags)),
        ("Lyrics language", _language(query.text.language) is not None),
        ("Vocals", query.sound.vocal_instrumental is not None),
        ("Acoustics", query.sound.acoustic_electric is not None),
        ("Singer", query.sound.gender is not None),
        ("Speed", bool(query.sound.speeds)),
        ("Featured tracks only", query.span.featured),
    )
    return tuple(name for name, is_set in checks if is_set)


def _duration_fits(duration: int, minimum: int | None, maximum: int | None) -> bool:
    """Check a track length against a duration window.

    Args:
        duration: Track length in seconds.
        minimum: Shortest allowed length, or None for no lower bound.
        maximum: Longest allowed length, or None for no upper bound.

    Returns:
        True when the length is inside the window.
    """
    return (minimum is None or duration >= minimum) and (maximum is None or duration <= maximum)


def _validate_album_query(query: AlbumQuery) -> None:
    """Check that an album query only uses supported values.

    Args:
        query: Query to check.

    Raises:
        JamendoError: If the window or the sort order is invalid.
    """
    if not _page_ok(query.limit, query.offset):
        raise JamendoError(_INVALID_PAGE)
    if query.order not in _ALBUM_ORDERS:
        raise JamendoError(_UNSUPPORTED_ORDER)
    if not _artist_ids_ok(query.artist_ids):
        raise JamendoError(_INVALID_ID)


def _validation_error(query: TrackQuery) -> str | None:
    """Find the first problem in a query.

    Args:
        query: Query to check.

    Returns:
        An error message, or None when the query is valid.
    """
    page = query.page
    language = _language(query.text.language)
    checks = (
        (_page_ok(page.limit, page.offset), _INVALID_PAGE),
        (page.audio_format in _AUDIO_FORMAT_DETAILS, _UNSUPPORTED_FORMAT),
        (page.order in _ORDERS, _UNSUPPORTED_ORDER),
        (query.text.tag_mode in _TAG_MODE_VALUES, _UNSUPPORTED_FILTER),
        (_known(query.sound.vocal_instrumental, _VOCAL_VALUES), _UNSUPPORTED_FILTER),
        (_known(query.sound.acoustic_electric, _ACOUSTIC_VALUES), _UNSUPPORTED_FILTER),
        (_known(query.sound.gender, _GENDER_VALUES), _UNSUPPORTED_FILTER),
        (_all_known(query.sound.speeds, _SPEED_VALUES), _UNSUPPORTED_FILTER),
        (_tags_ok(query.text.tags), _UNSUPPORTED_FILTER),
        (_artist_ids_ok(query.artist_ids), _INVALID_ID),
        (_language_ok(language), _INVALID_LANGUAGE),
        (_duration_ok(query.span.duration_min, query.span.duration_max), _INVALID_DURATION),
    )
    for passed, message in checks:
        if not passed:
            return message
    return None


def _page_ok(limit: int, offset: int) -> bool:
    """Check the page size and offset.

    Args:
        limit: Maximum number of results.
        offset: Index of the first result.

    Returns:
        True when the limit is within bounds and the offset is not negative.
    """
    return _MIN_PAGE_SIZE <= limit <= _MAX_PAGE_SIZE and offset >= _MIN_OFFSET


def _known(value: str | None, allowed: frozenset[str]) -> bool:
    """Check that an optional value is one of the allowed ones.

    Args:
        value: Value to check, or None.
        allowed: Accepted values.

    Returns:
        True when the value is None or allowed.
    """
    return value is None or value in allowed


def _all_known(values: tuple[str, ...], allowed: frozenset[str]) -> bool:
    """Check that every value is one of the allowed ones.

    Args:
        values: Values to check.
        allowed: Accepted values.

    Returns:
        True when all values are allowed.
    """
    return all(item in allowed for item in values)


def _artist_ids_ok(artist_ids: tuple[str, ...]) -> bool:
    """Check the artist filter.

    Args:
        artist_ids: Artist ids to check.

    Returns:
        True when there are not too many ids and each one is a number.
    """
    if len(artist_ids) > MAX_ARTIST_FILTER:
        return False
    return all(item.isascii() and item.isdigit() for item in artist_ids)


def _tags_ok(tags: tuple[str, ...]) -> bool:
    """Check that every tag is valid.

    Args:
        tags: Tags to check.

    Returns:
        True when all tags are valid.
    """
    return all(_tag_ok(tag) for tag in tags)


def _tag_ok(tag: str) -> bool:
    """Check that a tag is non-blank and has no separator characters.

    Args:
        tag: Tag to check.

    Returns:
        True when the tag is valid.
    """
    stripped = tag.strip()
    if not stripped:
        return False
    return all(character not in _TAG_SEPARATORS for character in stripped)


def _language_ok(value: str | None) -> bool:
    """Check that a language code is two ASCII letters.

    Args:
        value: Normalized language code, or None.

    Returns:
        True when the code is missing or well formed.
    """
    if value is None:
        return True
    return len(value) == _LANGUAGE_CODE_LENGTH and value.isalpha() and value.isascii()


def _duration_ok(minimum: int | None, maximum: int | None) -> bool:
    """Check that the duration window is valid.

    Args:
        minimum: Lower bound in seconds, or None.
        maximum: Upper bound in seconds, or None.

    Returns:
        True when both bounds are in range and the minimum does not exceed the maximum.
    """
    if minimum is not None and minimum < _MIN_DURATION_SECONDS:
        return False
    if maximum is not None and (maximum < _MIN_DURATION_SECONDS or maximum > MAX_DURATION_SECONDS):
        return False
    return minimum is None or maximum is None or minimum <= maximum


def _decode(body: bytes) -> dict[str, object]:
    """Parse a response body as a JSON object.

    Args:
        body: Raw response body.

    Returns:
        The decoded JSON object.

    Raises:
        JamendoError: If the body is not valid JSON or not an object.
    """
    try:
        payload = json.loads(body)
    except ValueError as exc:
        raise JamendoError(_INVALID_JSON) from exc
    return _as_dict(payload)


def _failure_message(body: bytes) -> str:
    """Pick the error message to show for an HTTP error response.

    Args:
        body: Raw response body.

    Returns:
        The message Jamendo put in the body, or a generic one when there is none.
    """
    try:
        payload = read_object(json.loads(body))
    except ValueError:
        return UNREACHABLE
    headers = None if payload is None else read_object(payload.get("headers"))
    message = None if headers is None else read_text(headers.get("error_message"))
    return message or UNREACHABLE


def _track_page(
    headers: Mapping[str, object], tracks: tuple[Track, ...], page: PageRequest
) -> TrackPage:
    """Wrap parsed tracks in a page.

    Args:
        headers: The ``headers`` object of the API response.
        tracks: Parsed tracks.
        page: Request that produced them.

    Returns:
        The page of tracks.
    """
    return TrackPage(
        tracks=tracks,
        total=_total(headers, len(tracks)),
        offset=page.offset,
        limit=page.limit,
    )


def _raise_for_status(headers: Mapping[str, object]) -> None:
    """Raise when the API reports a failure.

    Args:
        headers: The ``headers`` object of the API response.

    Raises:
        JamendoError: If the status is not a success.
    """
    if headers.get("status") == _SUCCESS_STATUS:
        return
    raise JamendoError(_error_message(headers))


def _error_message(headers: Mapping[str, object]) -> str:
    """Pick the error message to show for a failed response.

    Args:
        headers: The ``headers`` object of the API response.

    Returns:
        The API's message, or a generic one when it has none.
    """
    message = read_text(headers.get("error_message"))
    return message or _REQUEST_FAILED


def _total(headers: Mapping[str, object], fallback: int) -> int:
    """Read the total result count.

    Args:
        headers: The ``headers`` object of the API response.
        fallback: Value to use when the count is missing or invalid.

    Returns:
        The number of results matching the whole search.
    """
    parsed = read_int(headers.get("results_fullcount"))
    if parsed is None or parsed < _MIN_OFFSET:
        return fallback
    return parsed


def _parse_all[T](items: list[object], parse: Callable[[object], T | None]) -> tuple[T, ...]:
    """Parse result items, skipping the ones that are not usable.

    Args:
        items: Raw result items.
        parse: Parser returning None for unusable items.

    Returns:
        The usable parsed items.
    """
    parsed: list[T] = []
    for item in items:
        value = parse(item)
        if value is not None:
            parsed.append(value)
    return tuple(parsed)


def _nested_items(results: list[object], key: str) -> list[object]:
    """Collect the items every result lists under a key.

    Endpoints such as ``users/tracks`` return the user with their tracks nested inside.

    Args:
        results: Raw result items.
        key: Name of the nested array, e.g. ``tracks``.

    Returns:
        The nested items of all results, in order.
    """
    items: list[object] = []
    for result in results:
        raw = read_object(result)
        nested = None if raw is None else read_list(raw.get(key))
        if nested is not None:
            items.extend(nested)
    return items


def _album_tracks(results: list[object]) -> tuple[Track, ...]:
    """Parse the tracks nested in album results, filling in what they share with the album.

    Args:
        results: Raw album items with nested tracks.

    Returns:
        The usable tracks of all albums.
    """
    tracks: list[Track] = []
    for result in results:
        album = read_object(result)
        if album is None:
            continue
        defaults = {key: album.get(source) for key, source in _ALBUM_TRACK_DEFAULTS.items()}
        for item in read_list(album.get("tracks")) or []:
            track = _try_parse_track(item, defaults)
            if track is not None:
                tracks.append(track)
    return tuple(tracks)


def _interleave(
    batches: list[tuple[Track, ...]],
    exclude: frozenset[str],
    limit: int,
) -> tuple[Track, ...]:
    """Take tracks from each batch in turn, skipping excluded ids and repeats.

    Args:
        batches: Lists of tracks to mix.
        exclude: Track ids to leave out.
        limit: Maximum number of tracks to return.

    Returns:
        The mixed tracks.
    """
    seen = set(exclude)
    picked: list[Track] = []
    for row in zip_longest(*batches):
        for track in row:
            if track is None or track.id in seen:
                continue
            seen.add(track.id)
            picked.append(track)
            if len(picked) >= limit:
                return tuple(picked)
    return tuple(picked)


def _try_parse_track(item: object, defaults: Mapping[str, object] | None = None) -> Track | None:
    """Parse one track item.

    Args:
        item: Raw track item.
        defaults: Values to use for fields the item leaves blank, e.g. from its album.

    Returns:
        The track, or None when required fields are missing.
    """
    raw = read_object(item)
    if raw is None:
        return None
    for key, value in (defaults or {}).items():
        if read_text(raw.get(key)) is None:
            raw[key] = value
    identity = _identity(raw)
    audio_url = _jamendo_url(raw.get("audio"))
    if identity is None or audio_url is None:
        return None
    track_id, name, artist_name = identity
    return _track_from(raw, track_id, name, artist_name, audio_url)


def _track_from(
    raw: Mapping[str, object],
    track_id: str,
    name: str,
    artist_name: str,
    audio_url: str,
) -> Track:
    """Build a track from validated required fields and optional raw ones.

    Args:
        raw: Raw result item.
        track_id: Jamendo track id.
        name: Track title.
        artist_name: Name of the artist.
        audio_url: Streaming URL.

    Returns:
        The track.
    """
    duration = read_int(raw.get("duration"))
    image_url = _jamendo_url(raw.get("image")) or _jamendo_url(raw.get("album_image"))
    return Track(
        id=track_id,
        name=name,
        artist_name=artist_name,
        album_name=_optional_text(raw.get("album_name")),
        duration=_MIN_DURATION_SECONDS if duration is None else duration,
        audio_url=audio_url,
        download_url=_jamendo_url(raw.get("audiodownload")) or "",
        download_allowed=read_flag(raw.get("audiodownload_allowed")),
        image_url=image_url or "",
        license_url=_optional_text(raw.get("license_ccurl")),
        genres=_genres(raw),
        artist_id=_optional_text(raw.get("artist_id")),
        album_id=_optional_text(raw.get("album_id")),
    )


def _identity(raw: Mapping[str, object]) -> tuple[str, str, str] | None:
    """Read the required id, title, and artist of a result item.

    Args:
        raw: Raw result item.

    Returns:
        The id, title, and artist, or None when any is missing.
    """
    track_id = read_text(raw.get("id"))
    name = read_text(raw.get("name"))
    artist_name = read_text(raw.get("artist_name"))
    if track_id is None or name is None or artist_name is None:
        return None
    return track_id, name, artist_name


def _genres(raw: Mapping[str, object]) -> tuple[str, ...]:
    """Read the genre tags of a result item.

    Args:
        raw: Raw result item.

    Returns:
        The non-blank genre names.
    """
    info = read_object(raw.get("musicinfo"))
    tags = None if info is None else read_object(info.get("tags"))
    genres = None if tags is None else read_list(tags.get("genres"))
    if genres is None:
        return ()
    return tuple(item.strip() for item in genres if isinstance(item, str) and item.strip())


def _id_and_name(item: object) -> tuple[dict[str, object], str, str] | None:
    """Read the object, id, and name every catalog item has.

    Args:
        item: Raw result item.

    Returns:
        The object, its id, and its name, or None when any of them is missing.
    """
    raw = read_object(item)
    if raw is None:
        return None
    item_id = read_text(raw.get("id"))
    name = read_text(raw.get("name"))
    if item_id is None or name is None:
        return None
    return raw, item_id, name


def _parse_album(item: object) -> Album | None:
    """Parse one album item.

    Args:
        item: Raw album item.

    Returns:
        The album, or None when its id or name is missing.
    """
    found = _id_and_name(item)
    if found is None:
        return None
    raw, album_id, name = found
    return Album(
        id=album_id,
        name=name,
        artist_name=_optional_text(raw.get("artist_name")),
        artist_id=_optional_text(raw.get("artist_id")),
        release_date=_optional_text(raw.get("releasedate")),
        image_url=_jamendo_url(raw.get("image")) or "",
    )


def _parse_artist(item: object) -> Artist | None:
    """Parse one artist item.

    Args:
        item: Raw artist item.

    Returns:
        The artist, or None when its id or name is missing.
    """
    found = _id_and_name(item)
    if found is None:
        return None
    raw, artist_id, name = found
    return Artist(id=artist_id, name=name, image_url=_jamendo_url(raw.get("image")) or "")


def _parse_playlist(item: object) -> Playlist | None:
    """Parse one playlist item.

    Args:
        item: Raw playlist item.

    Returns:
        The playlist, or None when its id or name is missing.
    """
    found = _id_and_name(item)
    if found is None:
        return None
    raw, playlist_id, name = found
    return Playlist(
        id=playlist_id,
        name=name,
        user_name=_optional_text(raw.get("user_name")),
        creation_date=_optional_text(raw.get("creationdate")),
    )


def _parse_user(item: object) -> JamendoUser | None:
    """Parse one user item.

    Args:
        item: Raw user item.

    Returns:
        The user, or None when their id or name is missing.
    """
    found = _id_and_name(item)
    if found is None:
        return None
    raw, user_id, name = found
    return JamendoUser(
        id=user_id,
        name=name,
        display_name=_optional_text(raw.get("dispname")),
        image_url=_jamendo_url(raw.get("image")) or "",
    )


def _jamendo_url(value: object) -> str | None:
    """Read a URL that must be on Jamendo.

    Args:
        value: Raw value.

    Returns:
        The URL, or None when it is missing or not on Jamendo.
    """
    url = read_text(value)
    if url is None or not is_jamendo_media_url(url):
        return None
    return url


def _optional_text(value: object) -> str:
    """Read optional text.

    Args:
        value: Raw value.

    Returns:
        The text, or an empty string when it is missing.
    """
    return read_text(value) or ""


def _as_dict(value: object) -> dict[str, object]:
    """Require a JSON object.

    Args:
        value: Raw value.

    Returns:
        The object with string keys.

    Raises:
        JamendoError: If the value is not an object.
    """
    parsed = read_object(value)
    if parsed is None:
        raise JamendoError(_INVALID_RESPONSE)
    return parsed


def _as_list(value: object) -> list[object]:
    """Require a JSON array.

    Args:
        value: Raw value.

    Returns:
        The items of the array.

    Raises:
        JamendoError: If the value is not an array.
    """
    parsed = read_list(value)
    if parsed is None:
        raise JamendoError(_INVALID_RESPONSE)
    return parsed


def _audio_details(audio_format: str) -> tuple[str, str]:
    """Look up the extension and MIME type of an audio format.

    Args:
        audio_format: Jamendo audio format code.

    Returns:
        The file extension and MIME type.

    Raises:
        JamendoError: If the format is not supported.
    """
    try:
        return _AUDIO_FORMAT_DETAILS[audio_format]
    except KeyError as exc:
        raise JamendoError(_UNSUPPORTED_FORMAT) from exc


def _filename_stem(track: Track) -> str:
    """Build the file name without extension for a track.

    Args:
        track: Track being downloaded.

    Returns:
        A sanitized artist and title, falling back to the id or a default name.
    """
    parts = [part for part in (track.artist_name, track.name) if part.strip()]
    stem = _sanitize_filename(" - ".join(parts))
    if stem:
        return stem
    fallback = _sanitize_filename(track.id)
    return fallback or _FILENAME_FALLBACK


def _sanitize_filename(value: str) -> str:
    """Replace unsafe characters and shorten a file name.

    Args:
        value: Raw file name stem.

    Returns:
        A name that is safe to use on common file systems.
    """
    cleaned = "".join(
        character if _filename_character_ok(character) else "_" for character in value
    )
    return " ".join(cleaned.split()).strip(" .")[:_MAX_FILENAME_STEM].strip(" .")


def _filename_character_ok(character: str) -> bool:
    """Check that a character is safe in a file name.

    Args:
        character: Single character.

    Returns:
        True when the character is printable and not on the unsafe list.
    """
    return character.isprintable() and character not in _UNSAFE_FILENAME_CHARACTERS
