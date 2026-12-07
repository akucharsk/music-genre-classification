# Copyright (C) 2026 Antoni Kucharski
"""Jamendo API client for tracks, albums, playlists, and a logged-in user's library."""

from __future__ import annotations

from dataclasses import replace
from itertools import zip_longest
from typing import TYPE_CHECKING

from music_genre_classification.jamendo.audio import TrackAudio, check_audio_format, format_params
from music_genre_classification.jamendo.errors import JamendoError
from music_genre_classification.jamendo.models import AlbumPage, TrackPage
from music_genre_classification.jamendo.parsing import (
    nested_items,
    parse_album,
    parse_album_tracks,
    parse_all,
    parse_artist,
    parse_playlist,
    parse_track,
    parse_user,
)
from music_genre_classification.jamendo.queries import (
    MAX_PAGE_SIZE,
    check_mark,
    check_relations,
    check_window,
    checked_id,
    joined_ids,
)
from music_genre_classification.jamendo.responses import (
    check_write,
    match_count,
    read_results,
    successful_body,
)
from music_genre_classification.jamendo.transport import JamendoTransport
from music_genre_classification.jamendo.urls import API_ROOT

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    import httpx

    from music_genre_classification.jamendo.audio import AudioFormat
    from music_genre_classification.jamendo.models import (
        Album,
        Artist,
        JamendoUser,
        Playlist,
        Track,
    )
    from music_genre_classification.jamendo.queries import (
        AlbumQuery,
        PageRequest,
        TrackMark,
        TrackQuery,
        TrackRelation,
    )
    from music_genre_classification.jamendo.responses import Headers

MAX_RECOMMENDATION_SEEDS = 5
_RESPONSE_FORMAT = "json"
_COVER_IMAGE_SIZE = "200"  # pixels
_TRACK_TYPES = "single albumtrack"
_FULL_COUNT = "true"
_INCLUDE_MUSICINFO = "musicinfo"
_LIBRARY_ORDER = "updatedate_desc"
_POSITION_ORDER = "track_position"
_PROBE_ORDER = "popularity_total"
_ONE_RESULT = 1

_MISSING_CLIENT_ID = "Jamendo client id is missing."
_NOT_LOGGED_IN = "You are not logged in to Jamendo."
_MISSING_USER = "Jamendo did not return the logged-in user."


class JamendoClient(JamendoTransport):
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
        super().__init__(http)
        self._client_id = stripped
        self._base_url = base_url.rstrip("/")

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
        query.validate()
        params = query.to_params() | {
            "fullcount": _FULL_COUNT,
            "imagesize": _COVER_IMAGE_SIZE,
            "include": _INCLUDE_MUSICINFO,
            "type": _TRACK_TYPES,
        }
        headers, results = self._get("tracks", params)
        page = _track_page(headers, parse_all(results, parse_track), query.page)
        if page.tracks or page.total > 0 or self._track_search_works():
            return page
        return self._tracks_from_albums(query)

    def similar_tracks(self, track_id: str, page: PageRequest) -> TrackPage:
        """Return tracks that Jamendo considers similar to a track, most similar first.

        Args:
            track_id: Jamendo id of the track to find neighbors of.
            page: Audio format and result window; the sort order is ignored.

        Returns:
            The requested page of similar tracks.
        """
        page.validate()
        params = page.to_params() | {
            "id": checked_id(track_id),
            "imagesize": _COVER_IMAGE_SIZE,
            "include": _INCLUDE_MUSICINFO,
        }
        headers, results = self._get("tracks/similar", params)
        return _track_page(headers, parse_all(results, parse_track), page)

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
        first_page = replace(page, offset=0)
        batches = [self.similar_tracks(seed.id, first_page).tracks for seed in chosen]
        known = exclude | {seed.id for seed in chosen}
        return _interleave(batches, known, page.limit)

    def search_albums(self, query: AlbumQuery) -> AlbumPage:
        """Return one page of albums matching a query.

        Args:
            query: Search to run.

        Returns:
            The requested page of albums.
        """
        query.validate()
        params = query.to_params() | {"fullcount": _FULL_COUNT, "imagesize": _COVER_IMAGE_SIZE}
        headers, results = self._get("albums", params)
        albums = parse_all(results, parse_album)
        return AlbumPage(
            albums=albums,
            total=match_count(headers, len(albums)),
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
        _headers, results = self._get("albums/tracks", _listing_params(album_id, audio_format))
        return parse_album_tracks(results)

    def playlist_tracks(self, playlist_id: str, audio_format: AudioFormat) -> tuple[Track, ...]:
        """Return the tracks of a playlist in playlist order.

        Args:
            playlist_id: Jamendo playlist id.
            audio_format: Audio format used for streaming and downloads.

        Returns:
            The playlist's tracks.
        """
        params = _listing_params(playlist_id, audio_format)
        _headers, results = self._get("playlists/tracks", params)
        return parse_all(nested_items(results, "tracks"), parse_track)

    def user_playlists(self, user_id: str, limit: int = MAX_PAGE_SIZE) -> tuple[Playlist, ...]:
        """Return the playlists a user made.

        Args:
            user_id: Jamendo user id.
            limit: Maximum number of playlists to return.

        Returns:
            The user's playlists.
        """
        check_window(limit)
        params = {"limit": str(limit), "user_id": checked_id(user_id)}
        _headers, results = self._get("playlists", params)
        return parse_all(results, parse_playlist)

    def current_user(self, access_token: str) -> JamendoUser:
        """Return the user an access token belongs to.

        Args:
            access_token: OAuth access token of the user.

        Returns:
            The logged-in user.

        Raises:
            JamendoError: If Jamendo does not return a user.
        """
        _headers, results = self._get("users", _library_params(access_token, _ONE_RESULT))
        users = parse_all(results, parse_user)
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
        """
        page.validate()
        check_relations(relations)
        params = page.to_params() | {
            "access_token": _checked_token(access_token),
            "order": _LIBRARY_ORDER,
            "track_type": _TRACK_TYPES,
            "album_imagesize": _COVER_IMAGE_SIZE,
        }
        if relations:
            params["relation"] = joined_ids(relations)
        _headers, results = self._get("users/tracks", params)
        return parse_all(nested_items(results, "tracks"), parse_track)

    def followed_artists(self, access_token: str, limit: int = MAX_PAGE_SIZE) -> tuple[Artist, ...]:
        """Return the artists a user is a fan of, most recently followed first.

        Args:
            access_token: OAuth access token of the user.
            limit: Maximum number of artists to return.

        Returns:
            The followed artists.
        """
        params = _library_params(access_token, limit) | {"order": _LIBRARY_ORDER}
        _headers, results = self._get("users/artists", params)
        return parse_all(nested_items(results, "artists"), parse_artist)

    def saved_albums(self, access_token: str, limit: int = MAX_PAGE_SIZE) -> tuple[Album, ...]:
        """Return the albums a user added to "my albums", most recently added first.

        Args:
            access_token: OAuth access token of the user.
            limit: Maximum number of albums to return.

        Returns:
            The saved albums.
        """
        params = _library_params(access_token, limit) | {
            "order": _LIBRARY_ORDER,
            "album_imagesize": _COVER_IMAGE_SIZE,
        }
        _headers, results = self._get("users/albums", params)
        return parse_all(nested_items(results, "albums"), parse_album)

    def mark_track(self, access_token: str, track_id: str, mark: TrackMark) -> None:
        """Add a track to the user's favorites or likes.

        Args:
            access_token: OAuth access token of the user.
            track_id: Jamendo track id.
            mark: Whether to favorite or like the track.
        """
        check_mark(mark)
        self._post(f"setuser/{mark}", access_token, {"track_id": checked_id(track_id)})

    def follow_artist(self, access_token: str, artist_id: str) -> None:
        """Make the user a fan of an artist.

        Args:
            access_token: OAuth access token of the user.
            artist_id: Jamendo artist id.
        """
        self._post("setuser/fan", access_token, {"artist_id": checked_id(artist_id)})

    def save_album(self, access_token: str, album_id: str) -> None:
        """Add an album to the user's "my albums".

        Args:
            access_token: OAuth access token of the user.
            album_id: Jamendo album id.
        """
        self._post("setuser/myalbum", access_token, {"album_id": checked_id(album_id)})

    def download(self, url: str) -> bytes:
        """Download audio bytes from a Jamendo URL.

        Args:
            url: Jamendo media URL.

        Returns:
            The audio file contents.
        """
        return successful_body(self._request("GET", url))

    def _track_search_works(self) -> bool:
        """Check whether Jamendo's track search finds anything at all.

        Returns:
            True when a search with no filters returns a track.
        """
        params = {"limit": str(_ONE_RESULT), "order": _PROBE_ORDER}
        _headers, results = self._get("tracks", params)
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
        for album_query in query.album_fallbacks():
            albums = self.search_albums(album_query)
            if albums.total > 0 or albums.albums:
                break
        return TrackPage(
            tracks=self._first_fitting_tracks(albums.albums, query),
            total=albums.total,
            offset=query.page.offset,
            limit=query.page.limit,
            from_albums=True,
            skipped_filters=query.album_skipped_filters(),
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
        params = format_params(query.page.audio_format) | {
            "id": joined_ids(checked_id(album.id) for album in albums),
            "order": _POSITION_ORDER,
            "imagesize": _COVER_IMAGE_SIZE,
            "limit": str(len(albums)),
        }
        _headers, results = self._get("albums/tracks", params)
        first_tracks: dict[str, Track] = {}
        for track in parse_album_tracks(results):
            if query.span.admits(track.duration):
                first_tracks.setdefault(track.album_id, track)
        return tuple(first_tracks[album.id] for album in albums if album.id in first_tracks)

    def _get(self, path: str, params: Mapping[str, str]) -> tuple[Headers, list[object]]:
        """Call a read endpoint.

        Args:
            path: Endpoint path below the API root, e.g. ``albums/tracks``.
            params: Endpoint-specific query parameters.

        Returns:
            The ``headers`` object and the ``results`` array of the response.
        """
        query = {"client_id": self._client_id, "format": _RESPONSE_FORMAT, **params}
        return read_results(successful_body(self._request("GET", self._url(path), params=query)))

    def _post(self, path: str, access_token: str, fields: Mapping[str, str]) -> None:
        """Call a write endpoint on behalf of the user.

        Args:
            path: Endpoint path below the API root, e.g. ``setuser/like``.
            access_token: OAuth access token of the user.
            fields: Endpoint-specific form fields.
        """
        data = {
            "client_id": self._client_id,
            "format": _RESPONSE_FORMAT,
            "access_token": _checked_token(access_token),
            **fields,
        }
        check_write(successful_body(self._request("POST", self._url(path), data=data)))

    def _url(self, path: str) -> str:
        """Return the URL of an endpoint.

        Args:
            path: Endpoint path below the API root.

        Returns:
            The endpoint URL with a trailing slash.
        """
        return f"{self._base_url}/{path}/"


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
    the artist disallows downloads. An unsupported format raises ``JamendoError`` before
    anything is fetched.

    Args:
        client_id: Jamendo client id.
        track: Track to fetch.
        audio_format: Jamendo audio format code the track's stream URL was requested in.

    Returns:
        The track together with its audio.
    """
    check_audio_format(audio_format)
    return TrackAudio(track, audio_format, download_audio(client_id, track.audio_url))


def _listing_params(listing_id: str, audio_format: str) -> dict[str, str]:
    """Build the parameters that list the tracks of one album or playlist.

    Args:
        listing_id: Jamendo album or playlist id.
        audio_format: Audio format used for streaming and downloads.

    Returns:
        Query parameters for an album or playlist tracks endpoint.
    """
    check_audio_format(audio_format)
    return format_params(audio_format) | {
        "id": checked_id(listing_id),
        "order": _POSITION_ORDER,
        "imagesize": _COVER_IMAGE_SIZE,
    }


def _library_params(access_token: str, limit: int) -> dict[str, str]:
    """Build the parameters shared by requests about the logged-in user.

    Args:
        access_token: OAuth access token of the user.
        limit: Maximum number of results.

    Returns:
        Query parameters with the limit and the token.
    """
    check_window(limit)
    return {"limit": str(limit), "access_token": _checked_token(access_token)}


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


def _track_page(headers: Headers, tracks: tuple[Track, ...], page: PageRequest) -> TrackPage:
    """Wrap parsed tracks in a page.

    Args:
        headers: The ``headers`` object of the API response.
        tracks: Parsed tracks.
        page: Request that produced them.

    Returns:
        The page of tracks.
    """
    total = match_count(headers, len(tracks))
    return TrackPage(tracks=tracks, total=total, offset=page.offset, limit=page.limit)


def _interleave(
    batches: Iterable[tuple[Track, ...]],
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
