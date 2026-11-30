# Copyright (C) 2026 Antoni Kucharski
"""Streamlit cards for Jamendo tracks, albums, and playlists, shared by every Jamendo tab."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import streamlit as st

from music_genre_classification import jamendo
from music_genre_classification.jamendo import (
    JamendoError,
    PageRequest,
    audio_mime,
    download_audio,
    download_filename,
    download_track,
    is_jamendo_media_url,
)
from music_genre_classification.upload_view import load_sent_track, open_upload_tab, sent_track

if TYPE_CHECKING:
    from collections.abc import Callable

    from music_genre_classification.jamendo import (
        Album,
        AudioFormat,
        JamendoClient,
        Playlist,
        Track,
    )
    from music_genre_classification.jamendo_auth import Account

_SECONDS_PER_MINUTE = 60
_SIMILAR_LIMIT = 10
_MEMO_KEY = "jamendo_memo"
LIBRARY_PREFIX = "library:"
# Depth of a card: top-level cards show artwork, cards inside an album or playlist do not, and
# similar tracks are the deepest level, so they do not offer similar tracks of their own.
_TOP_DEPTH = 0
_LISTING_DEPTH = 1
_SIMILAR_DEPTH = 2
_ARTWORK_COLUMNS = (1, 4)
_DOWNLOAD_DISABLED = "Download disabled by the artist"
_NO_SIMILAR = "Jamendo found no similar tracks."
_EMPTY_LISTING = "No playable tracks."
_SEND_LABEL = "Send to analysis"
_SEND_HELP = "Load this track into the Upload tab and analyze it there like an uploaded file."
_OPEN_UPLOAD_LABEL = "Open in the Upload tab"
_OPEN_UPLOAD_HELP = "This track is loaded in the Upload tab. Go there to analyze it."


@dataclass(frozen=True, slots=True)
class JamendoContext:
    """What every Jamendo card needs to talk to the API.

    Attributes:
        client_id: Jamendo client id.
        audio_format: Jamendo audio format code of the playback and downloads.
        account: The logged-in user, or None when nobody is logged in.
    """

    client_id: str
    audio_format: AudioFormat = "mp32"
    account: Account | None = None

    def page(self, limit: int, order: str = "relevance") -> PageRequest:
        """Return a first-page request in this context's audio format.

        Args:
            limit: Maximum number of results.
            order: Jamendo sort order.

        Returns:
            The page request.
        """
        return PageRequest(order=order, audio_format=self.audio_format, limit=limit)


def open_client(client_id: str) -> JamendoClient:
    """Open a Jamendo client; looked up at call time so tests can swap the class.

    Args:
        client_id: Jamendo client id.

    Returns:
        A new client to use in a with-statement.
    """
    return jamendo.JamendoClient(client_id)


def remembered[T](key: str, load: Callable[[], T]) -> T:
    """Return a value loaded earlier in this browser session, loading it the first time.

    Streamlit reruns the whole page on every interaction; this keeps Jamendo from being asked
    for the same listing again each time. Failed loads are not remembered.

    Args:
        key: Name of the value; keys starting with ``LIBRARY_PREFIX`` belong to the user.
        load: Function that fetches the value.

    Returns:
        The remembered or freshly loaded value.
    """
    memo = st.session_state.get(_MEMO_KEY)
    if not isinstance(memo, dict):
        memo = {}
        st.session_state[_MEMO_KEY] = memo
    if key in memo:
        return cast("T", memo[key])
    value = load()
    memo[key] = value
    return value


def forget(prefix: str) -> None:
    """Drop the remembered values whose keys start with a prefix.

    Args:
        prefix: Key prefix, e.g. ``LIBRARY_PREFIX`` after the user's library changed.
    """
    memo = st.session_state.get(_MEMO_KEY)
    if isinstance(memo, dict):
        for key in [name for name in memo if str(name).startswith(prefix)]:
            del memo[key]


def page_label(offset: int, shown: int, total: int) -> str:
    """Describe the range of results on a page.

    Args:
        offset: Index of the first result on the page.
        shown: Number of results on the page.
        total: Number of results of the whole search.

    Returns:
        Text such as ``1-10 of 42``.
    """
    if shown <= 0:
        return f"0 of {total}"
    return f"{offset + 1}-{offset + shown} of {total}"


def page_buttons(offset: int, limit: int, total: int, key: str) -> int | None:
    """Show the previous and next page buttons.

    Args:
        offset: Index of the first result on the current page.
        limit: Results per page.
        total: Number of results of the whole search.
        key: Unique prefix for the button keys.

    Returns:
        The offset of the requested page, or None when no button was pressed.
    """
    previous_column, next_column = st.columns(2)
    with previous_column:
        previous = st.button("Previous page", key=f"{key}-previous", disabled=offset <= 0)
    with next_column:
        nxt = st.button("Next page", key=f"{key}-next", disabled=offset + limit >= total)
    if previous:
        return max(offset - limit, 0)
    if nxt:
        return offset + limit
    return None


def render_tracks(
    tracks: tuple[Track, ...],
    context: JamendoContext,
    key: str,
    depth: int = _TOP_DEPTH,
) -> None:
    """Show a list of track cards.

    Args:
        tracks: Tracks to show.
        context: Client id, audio format, and logged-in user.
        key: Unique prefix for the widget keys of this list.
        depth: How deeply the list is nested in other cards.
    """
    for index, track in enumerate(tracks):
        _render_track(track, context, f"{key}-{index}", depth)


def _render_track(
    track: Track,
    context: JamendoContext,
    key: str,
    depth: int = _TOP_DEPTH,
) -> None:
    """Show one track in a bordered container, with its cover at the top level.

    Args:
        track: Track to show.
        context: Client id, audio format, and logged-in user.
        key: Unique suffix for the widget keys of this track.
        depth: How deeply the card is nested in other cards.
    """
    with st.container(border=True):
        if depth == _TOP_DEPTH and is_jamendo_media_url(track.image_url):
            artwork, details = st.columns(_ARTWORK_COLUMNS)
            with artwork:
                st.image(track.image_url, width="stretch", alt=track.name)
            with details:
                _render_track_details(track, context, key, depth)
            return
        _render_track_details(track, context, key, depth)


def render_album(album: Album, context: JamendoContext, key: str, *, can_save: bool = True) -> None:
    """Show one album with its cover and a toggle that lists its tracks.

    Args:
        album: Album to show.
        context: Client id, audio format, and logged-in user.
        key: Unique suffix for the widget keys of this album.
        can_save: Whether to offer adding the album to the user's albums.
    """
    with st.container(border=True):
        if is_jamendo_media_url(album.image_url):
            artwork, details = st.columns(_ARTWORK_COLUMNS)
            with artwork:
                st.image(album.image_url, width="stretch", alt=album.name)
            with details:
                _render_album_details(album, context, key, can_save=can_save)
            return
        _render_album_details(album, context, key, can_save=can_save)


def render_playlist(playlist: Playlist, context: JamendoContext, key: str) -> None:
    """Show one playlist with a toggle that lists its tracks.

    Args:
        playlist: Playlist to show.
        context: Client id, audio format, and logged-in user.
        key: Unique suffix for the widget keys of this playlist.
    """
    with st.container(border=True):
        st.text(playlist.name)
        caption = _joined((playlist.user_name, playlist.creation_date))
        if caption:
            st.caption(caption)

        def _load() -> tuple[Track, ...]:
            """Fetch the playlist's tracks.

            Returns:
                The tracks of the playlist.
            """
            with open_client(context.client_id) as client:
                return client.playlist_tracks(playlist.id, context.audio_format)

        _render_listing(f"playlist:{playlist.id}:{context.audio_format}", _load, context, key)


def _run_action(
    context: JamendoContext, action: Callable[[JamendoClient, str], None], done: str
) -> None:
    """Change the logged-in user's library and report the outcome.

    Args:
        context: Client id, audio format, and logged-in user.
        action: Function that sends the change, given a client and the access token.
        done: Message shown when the change succeeded.
    """
    account = context.account
    if account is None:
        return
    try:
        with open_client(context.client_id) as client:
            action(client, account.token.access_token)
    except JamendoError as error:
        st.error(str(error))
        return
    forget(LIBRARY_PREFIX)
    st.success(done)


def _render_track_details(track: Track, context: JamendoContext, key: str, depth: int) -> None:
    """Show the title, player, buttons, and license of a track.

    Args:
        track: Track to show.
        context: Client id, audio format, and logged-in user.
        key: Unique suffix for the widget keys of this track.
        depth: How deeply the card is nested in other cards.
    """
    st.text(track.name)
    st.caption(_summary(track))
    _render_player(track, context.audio_format)
    _render_download(track, context, key)
    _render_send(track, context, key)
    _render_track_actions(track, context, key)
    if track.license_url:
        st.caption(f"License: {track.license_url}")
    if depth < _SIMILAR_DEPTH:
        _render_similar(track, context, key)


def _summary(track: Track) -> str:
    """Summarize a track on one line.

    Args:
        track: Track to describe.

    Returns:
        Artist, album, duration, and genres separated by bars.
    """
    parts = [track.artist_name]
    if track.album_name:
        parts.append(track.album_name)
    parts.append(_clock(track.duration))
    if track.genres:
        parts.append(", ".join(track.genres))
    return " | ".join(parts)


def _clock(duration: int) -> str:
    """Format a duration as minutes and seconds.

    Args:
        duration: Length in seconds.

    Returns:
        Text such as ``2:05``.
    """
    minutes, seconds = divmod(max(duration, 0), _SECONDS_PER_MINUTE)
    return f"{minutes}:{seconds:02d}"


def _joined(parts: tuple[str, ...]) -> str:
    """Join the non-empty parts of a caption with bars.

    Args:
        parts: Caption parts, possibly empty.

    Returns:
        The non-empty parts separated by bars.
    """
    return " | ".join(part for part in parts if part)


def _render_player(track: Track, audio_format: str) -> None:
    """Show an audio player for the track's stream.

    Args:
        track: Track to play.
        audio_format: Jamendo audio format code of the stream.
    """
    if is_jamendo_media_url(track.audio_url):
        st.audio(track.audio_url, format=audio_mime(audio_format))


def _render_send(track: Track, context: JamendoContext, key: str) -> None:
    """Offer to load a track into the Upload tab, or to open that tab once the track is there.

    Args:
        track: Track to send.
        context: Client id and audio format of the track's stream.
        key: Unique suffix for the widget keys of this track.
    """
    if not is_jamendo_media_url(track.audio_url):
        return
    sent = sent_track()
    if sent is not None and sent.track.id == track.id and sent.audio_format == context.audio_format:
        st.button(
            _OPEN_UPLOAD_LABEL,
            key=f"open-upload-{key}",
            type="primary",
            help=_OPEN_UPLOAD_HELP,
            on_click=open_upload_tab,
        )
        return
    if st.button(_SEND_LABEL, key=f"send-{key}", help=_SEND_HELP):
        _send_to_upload(track, context)


def _send_to_upload(track: Track, context: JamendoContext) -> None:
    """Fetch a track and put it in the Upload tab in place of any uploaded file.

    Args:
        track: Track to fetch.
        context: Client id and audio format of the track's stream.
    """
    try:
        with st.spinner("Fetching from Jamendo"):
            sent = download_track(context.client_id, track, context.audio_format)
    except JamendoError as error:
        st.error(str(error))
        return
    load_sent_track(sent)
    st.rerun()


def _render_download(track: Track, context: JamendoContext, key: str) -> None:
    """Offer a file download when the artist allows it.

    Args:
        track: Track to download.
        context: Client id and audio format of the download.
        key: Unique suffix for the widget key of this track.
    """
    if not track.can_download or not is_jamendo_media_url(track.download_url):
        st.caption(_DOWNLOAD_DISABLED)
        return
    url = track.download_url
    client_id = context.client_id

    def _fetch() -> bytes:
        """Download the track when the button is pressed.

        Returns:
            The audio file contents.
        """
        return download_audio(client_id, url)

    st.download_button(
        "Download",
        data=_fetch,
        file_name=download_filename(track, context.audio_format),
        mime=audio_mime(context.audio_format),
        key=f"download-{key}",
        help="Save this track from Jamendo.",
    )


def _render_track_actions(track: Track, context: JamendoContext, key: str) -> None:
    """Offer adding the track to the logged-in user's favorites or likes, or following its artist.

    Args:
        track: Track to act on.
        context: Client id, audio format, and logged-in user.
        key: Unique suffix for the widget keys of this track.
    """
    if context.account is None:
        return
    with st.popover("Save to Jamendo", key=f"save-{key}"):
        favorite = st.button("Add to favorites", key=f"favorite-{key}")
        like = st.button("Like", key=f"like-{key}")
        follow = bool(track.artist_id) and st.button(
            f"Follow {track.artist_name}", key=f"follow-{key}"
        )
    if favorite:
        _run_action(
            context,
            lambda client, token: client.mark_track(token, track.id, "favorite"),
            f"Added {track.name} to your Jamendo favorites.",
        )
    if like:
        _run_action(
            context,
            lambda client, token: client.mark_track(token, track.id, "like"),
            f"Liked {track.name} on Jamendo.",
        )
    if follow:
        _run_action(
            context,
            lambda client, token: client.follow_artist(token, track.artist_id),
            f"You now follow {track.artist_name} on Jamendo.",
        )


def _render_similar(track: Track, context: JamendoContext, key: str) -> None:
    """Offer a toggle that lists the tracks Jamendo finds similar to this one.

    Args:
        track: Track to find neighbours of.
        context: Client id, audio format, and logged-in user.
        key: Unique suffix for the widget keys of this track.
    """
    if not st.toggle("Similar tracks", key=f"similar-{key}"):
        return

    def _load() -> tuple[Track, ...]:
        """Fetch the similar tracks.

        Returns:
            The tracks Jamendo considers similar, most similar first.
        """
        with open_client(context.client_id) as client:
            return client.similar_tracks(track.id, context.page(_SIMILAR_LIMIT)).tracks

    try:
        similar = remembered(f"similar:{track.id}:{context.audio_format}", _load)
    except JamendoError as error:
        st.error(str(error))
        return
    if not similar:
        st.caption(_NO_SIMILAR)
        return
    render_tracks(similar, context, f"{key}-similar", _SIMILAR_DEPTH)


def _render_album_details(
    album: Album, context: JamendoContext, key: str, *, can_save: bool
) -> None:
    """Show the title, artist, save button, and track toggle of an album.

    Args:
        album: Album to show.
        context: Client id, audio format, and logged-in user.
        key: Unique suffix for the widget keys of this album.
        can_save: Whether to offer adding the album to the user's albums.
    """
    st.text(album.name)
    caption = _joined((album.artist_name, album.release_date))
    if caption:
        st.caption(caption)
    if (
        can_save
        and context.account is not None
        and st.button("Save to my albums", key=f"save-album-{key}")
    ):
        _run_action(
            context,
            lambda client, token: client.save_album(token, album.id),
            f"Added {album.name} to your Jamendo albums.",
        )

    def _load() -> tuple[Track, ...]:
        """Fetch the album's tracks.

        Returns:
            The tracks of the album.
        """
        with open_client(context.client_id) as client:
            return client.album_tracks(album.id, context.audio_format)

    _render_listing(f"album:{album.id}:{context.audio_format}", _load, context, key)


def _render_listing(
    memo_key: str,
    load: Callable[[], tuple[Track, ...]],
    context: JamendoContext,
    key: str,
) -> None:
    """Offer a toggle that shows the tracks of an album or playlist.

    Args:
        memo_key: Name under which the tracks are remembered.
        load: Function that fetches the tracks.
        context: Client id, audio format, and logged-in user.
        key: Unique suffix for the widget keys of the album or playlist.
    """
    if not st.toggle("Show tracks", key=f"tracks-{key}"):
        return
    try:
        with st.spinner("Loading tracks"):
            tracks = remembered(memo_key, load)
    except JamendoError as error:
        st.error(str(error))
        return
    if not tracks:
        st.caption(_EMPTY_LISTING)
        return
    render_tracks(tracks, context, f"{key}-track", _LISTING_DEPTH)
