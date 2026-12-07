# Copyright (C) 2026 Antoni Kucharski
"""Cards for Jamendo tracks, albums, and playlists, shared by every Jamendo tab."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING

import streamlit as st

from music_genre_classification.jamendo.audio import audio_mime, download_filename
from music_genre_classification.jamendo.client import download_audio, download_track
from music_genre_classification.jamendo.errors import JamendoError
from music_genre_classification.jamendo.urls import is_jamendo_url
from music_genre_classification.ui.jamendo.memo import LIBRARY_PREFIX, forget
from music_genre_classification.ui.upload import load_sent_track, open_upload_tab, sent_track

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from music_genre_classification.jamendo.client import JamendoClient
    from music_genre_classification.jamendo.models import Album, Playlist, Track
    from music_genre_classification.ui.jamendo.context import JamendoContext

# Sends one change of the user's library, given a client and the user's access token.
type LibraryChange = Callable[[JamendoClient, str], None]

# Depth of a card: top-level cards show artwork, cards inside an album or playlist do not, and
# similar tracks are the deepest level, so they do not offer similar tracks of their own.
_TOP_DEPTH = 0
_LISTING_DEPTH = 1
_SIMILAR_DEPTH = 2
_SECONDS_PER_MINUTE = 60
_SIMILAR_LIMIT = 10
_ARTWORK_COLUMNS = (1, 4)
_CAPTION_SEPARATOR = " | "
_DOWNLOAD_DISABLED = "Download disabled by the artist"
_NO_SIMILAR = "Jamendo found no similar tracks."
_EMPTY_LISTING = "No playable tracks."
_SEND_LABEL = "Send to analysis"
_SEND_HELP = "Load this track into the Upload tab and analyze it there like an uploaded file."
_OPEN_UPLOAD_LABEL = "Open in the Upload tab"
_OPEN_UPLOAD_HELP = "This track is loaded in the Upload tab. Go there to analyze it."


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
        with _card(track.image_url if depth == _TOP_DEPTH else "", track.name):
            _render_track_details(track, context, f"{key}-{index}", depth)


def render_album(album: Album, context: JamendoContext, key: str, *, can_save: bool = True) -> None:
    """Show one album with its cover and a toggle that lists its tracks.

    Args:
        album: Album to show.
        context: Client id, audio format, and logged-in user.
        key: Unique suffix for the widget keys of this album.
        can_save: Whether to offer adding the album to the user's albums.
    """
    with _card(album.image_url, album.name):
        st.text(album.name)
        _caption(album.artist_name, album.release_date)
        if (
            can_save
            and context.account is not None
            and st.button("Save to my albums", key=f"save-album-{key}")
        ):
            _change_library(
                context,
                lambda client, token: client.save_album(token, album.id),
                f"Added {album.name} to your Jamendo albums.",
            )
        _render_listing(
            f"album:{album.id}:{context.audio_format}",
            lambda client: client.album_tracks(album.id, context.audio_format),
            context,
            key,
        )


def render_playlist(playlist: Playlist, context: JamendoContext, key: str) -> None:
    """Show one playlist with a toggle that lists its tracks.

    Args:
        playlist: Playlist to show.
        context: Client id, audio format, and logged-in user.
        key: Unique suffix for the widget keys of this playlist.
    """
    with _card("", playlist.name):
        st.text(playlist.name)
        _caption(playlist.user_name, playlist.creation_date)
        _render_listing(
            f"playlist:{playlist.id}:{context.audio_format}",
            lambda client: client.playlist_tracks(playlist.id, context.audio_format),
            context,
            key,
        )


@contextmanager
def _card(image_url: str, name: str) -> Generator[None]:
    """Draw a bordered card, with the artwork beside its content when there is any.

    Args:
        image_url: Artwork URL; empty, or not on Jamendo, for a card without artwork.
        name: Name of what the card shows, used as the artwork's text alternative.

    Yields:
        Nothing; what is drawn inside the with-statement becomes the card's content.
    """
    with st.container(border=True):
        if not is_jamendo_url(image_url):
            yield
            return
        artwork, content = st.columns(_ARTWORK_COLUMNS)
        artwork.image(image_url, width="stretch", alt=name)
        with content:
            yield


def _caption(*parts: str) -> None:
    """Show the non-empty parts of a caption separated by bars, or nothing when all are empty.

    Args:
        *parts: Caption parts, possibly empty.
    """
    caption = _CAPTION_SEPARATOR.join(part for part in parts if part)
    if caption:
        st.caption(caption)


def _render_track_details(track: Track, context: JamendoContext, key: str, depth: int) -> None:
    """Show the title, player, buttons, and license of a track.

    Args:
        track: Track to show.
        context: Client id, audio format, and logged-in user.
        key: Unique suffix for the widget keys of this track.
        depth: How deeply the card is nested in other cards.
    """
    st.text(track.name)
    _caption(track.artist_name, track.album_name, _clock(track.duration), ", ".join(track.genres))
    if is_jamendo_url(track.audio_url):
        st.audio(track.audio_url, format=audio_mime(context.audio_format))
    _render_download(track, context, key)
    _render_send(track, context, key)
    _render_library_actions(track, context, key)
    if track.license_url:
        st.caption(f"License: {track.license_url}")
    if depth < _SIMILAR_DEPTH:
        _render_similar(track, context, key)


def _clock(duration: int) -> str:
    """Format a duration as minutes and seconds.

    Args:
        duration: Length in seconds.

    Returns:
        Text such as ``2:05``.
    """
    minutes, seconds = divmod(max(duration, 0), _SECONDS_PER_MINUTE)
    return f"{minutes}:{seconds:02d}"


def _render_download(track: Track, context: JamendoContext, key: str) -> None:
    """Offer a file download when the artist allows it.

    The file is only fetched when the button is pressed.

    Args:
        track: Track to download.
        context: Client id and audio format of the download.
        key: Unique suffix for the widget key of this track.
    """
    if not track.can_download or not is_jamendo_url(track.download_url):
        st.caption(_DOWNLOAD_DISABLED)
        return
    st.download_button(
        "Download",
        data=lambda: download_audio(context.client_id, track.download_url),
        file_name=download_filename(track, context.audio_format),
        mime=audio_mime(context.audio_format),
        key=f"download-{key}",
        help="Save this track from Jamendo.",
    )


def _render_send(track: Track, context: JamendoContext, key: str) -> None:
    """Offer to load a track into the Upload tab, or to open that tab once the track is there.

    Args:
        track: Track to send.
        context: Client id and audio format of the track's stream.
        key: Unique suffix for the widget keys of this track.
    """
    if not is_jamendo_url(track.audio_url):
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
    elif st.button(_SEND_LABEL, key=f"send-{key}", help=_SEND_HELP):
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


def _render_library_actions(track: Track, context: JamendoContext, key: str) -> None:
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
        _change_library(
            context,
            lambda client, token: client.mark_track(token, track.id, "favorite"),
            f"Added {track.name} to your Jamendo favorites.",
        )
    if like:
        _change_library(
            context,
            lambda client, token: client.mark_track(token, track.id, "like"),
            f"Liked {track.name} on Jamendo.",
        )
    if follow:
        _change_library(
            context,
            lambda client, token: client.follow_artist(token, track.artist_id),
            f"You now follow {track.artist_name} on Jamendo.",
        )


def _change_library(context: JamendoContext, change: LibraryChange, done: str) -> None:
    """Change the logged-in user's library and report the outcome.

    Args:
        context: Client id, audio format, and logged-in user.
        change: Function that sends the change, given a client and the access token.
        done: Message shown when the change succeeded.
    """
    if context.account is None:
        return
    token = context.account.token.access_token
    try:
        context.fetch(lambda client: change(client, token))
    except JamendoError as error:
        st.error(str(error))
        return
    forget(LIBRARY_PREFIX)
    st.success(done)


def _render_similar(track: Track, context: JamendoContext, key: str) -> None:
    """Offer a toggle that lists the tracks Jamendo finds similar to this one.

    Args:
        track: Track to find neighbors of.
        context: Client id, audio format, and logged-in user.
        key: Unique suffix for the widget keys of this track.
    """
    if not st.toggle("Similar tracks", key=f"similar-{key}"):
        return
    try:
        similar = context.fetch_once(
            f"similar:{track.id}:{context.audio_format}",
            lambda client: client.similar_tracks(track.id, context.page(_SIMILAR_LIMIT)).tracks,
        )
    except JamendoError as error:
        st.error(str(error))
        return
    if not similar:
        st.caption(_NO_SIMILAR)
        return
    render_tracks(similar, context, f"{key}-similar", _SIMILAR_DEPTH)


def _render_listing(
    memo_key: str,
    request: Callable[[JamendoClient], tuple[Track, ...]],
    context: JamendoContext,
    key: str,
) -> None:
    """Offer a toggle that shows the tracks of an album or playlist.

    Args:
        memo_key: Name under which the tracks are remembered.
        request: Function that fetches the tracks with a client.
        context: Client id, audio format, and logged-in user.
        key: Unique suffix for the widget keys of the album or playlist.
    """
    if not st.toggle("Show tracks", key=f"tracks-{key}"):
        return
    try:
        with st.spinner("Loading tracks"):
            tracks = context.fetch_once(memo_key, request)
    except JamendoError as error:
        st.error(str(error))
        return
    if not tracks:
        st.caption(_EMPTY_LISTING)
        return
    render_tracks(tracks, context, f"{key}-track", _LISTING_DEPTH)
