# Copyright (C) 2026 Antoni Kucharski
"""The My Jamendo tab: the logged-in user's library and recommendations."""

from __future__ import annotations

from typing import TYPE_CHECKING

import streamlit as st

from music_genre_classification.jamendo.client import MAX_RECOMMENDATION_SEEDS
from music_genre_classification.jamendo.errors import JamendoError
from music_genre_classification.jamendo.queries import MAX_ARTIST_FILTER, TrackQuery
from music_genre_classification.ui.jamendo.cards import render_album, render_playlist, render_tracks
from music_genre_classification.ui.jamendo.memo import LIBRARY_PREFIX, forget

if TYPE_CHECKING:
    from collections.abc import Callable

    from music_genre_classification.jamendo.accounts import Account
    from music_genre_classification.jamendo.models import Artist, Track
    from music_genre_classification.jamendo.queries import TrackRelation
    from music_genre_classification.ui.jamendo.context import JamendoContext

type _View = Callable[[JamendoContext, Account], None]

_VIEW_KEY = "library-view"
_LIBRARY_LIMIT = 50
_RECOMMENDATION_LIMIT = 20
_NEW_RELEASES_LIMIT = 20
_NAMES_SHOWN = 12
_LIKED: tuple[TrackRelation, ...] = ("favorite", "like")
_RELATION_OPTIONS: dict[str, tuple[TrackRelation, ...]] = {
    "Favorites and likes": _LIKED,
    "Favorites": ("favorite",),
    "Likes": ("like",),
}
_LOGGED_OUT = (
    "Log in with Jamendo in the sidebar to see your favorites, followed artists, albums, "
    "playlists, and recommendations."
)
_NO_SEEDS = "Favorite or like a few tracks on Jamendo to get recommendations here."
_NO_FAVORITES = "No tracks here yet. Use Save to Jamendo on any track to add one."
_NO_ARTISTS = (
    "You don't follow any artists yet. Use Save to Jamendo on a track to follow its artist."
)
_NO_ALBUMS = "You haven't saved any albums yet. Use Save to my albums in the Albums tab."
_NO_PLAYLISTS = "You haven't made any playlists on Jamendo yet."


def render_library(context: JamendoContext) -> None:
    """Show the logged-in user's recommendations, favorites, artists, albums, and playlists.

    Args:
        context: Client id, audio format, and logged-in user.
    """
    account = context.account
    if account is None:
        st.info(_LOGGED_OUT)
        return
    views: dict[str, _View] = {
        "For you": _render_recommendations,
        "Favorites": _render_favorites,
        "Artists": _render_artists,
        "Albums": _render_saved_albums,
        "Playlists": _render_playlists,
    }
    names = list(views)
    view = st.segmented_control("Show", names, default=names[0], required=True, key=_VIEW_KEY)
    if st.button("Refresh", key="library-refresh", help="Load your library from Jamendo again."):
        forget(LIBRARY_PREFIX)
    try:
        with st.spinner("Loading your Jamendo library"):
            views[view](context, account)
    except JamendoError as error:
        st.error(str(error))


def followed_artists(context: JamendoContext, account: Account) -> tuple[Artist, ...]:
    """Return the artists the user follows, loading them once per session.

    Args:
        context: Client id.
        account: The logged-in user.

    Returns:
        The followed artists, most recently followed first.
    """
    return context.fetch_once(
        f"{LIBRARY_PREFIX}artists",
        lambda client: client.followed_artists(account.token.access_token),
    )


def _marked_tracks(
    context: JamendoContext,
    account: Account,
    relations: tuple[TrackRelation, ...],
) -> tuple[Track, ...]:
    """Return the user's most recently marked tracks, loading them once per session.

    Args:
        context: Client id and audio format.
        account: The logged-in user.
        relations: Marks to include.

    Returns:
        The tracks, most recently marked first.
    """
    return context.fetch_once(
        f"{LIBRARY_PREFIX}tracks:{'+'.join(relations)}:{context.audio_format}",
        lambda client: client.user_tracks(
            account.token.access_token, relations, context.page(_LIBRARY_LIMIT)
        ),
    )


def _render_recommendations(context: JamendoContext, account: Account) -> None:
    """Show tracks similar to the ones the user recently favorited or liked.

    Args:
        context: Client id and audio format.
        account: The logged-in user.
    """
    seeds = _marked_tracks(context, account, _LIKED)
    if not seeds:
        st.info(_NO_SEEDS)
        return
    known = frozenset(track.id for track in seeds)
    tracks = context.fetch_once(
        f"{LIBRARY_PREFIX}for-you:{context.audio_format}",
        lambda client: client.recommend(seeds, context.page(_RECOMMENDATION_LIMIT), known),
    )
    names = ", ".join(seed.name for seed in seeds[:MAX_RECOMMENDATION_SEEDS])
    st.caption(f"Similar to tracks you recently favorited or liked: {names}.")
    if not tracks:
        st.info(_NO_SEEDS)
        return
    render_tracks(tracks, context, "for-you")


def _render_favorites(context: JamendoContext, account: Account) -> None:
    """Show the tracks the user favorited or liked.

    Args:
        context: Client id and audio format.
        account: The logged-in user.
    """
    label = str(st.radio("Tracks", list(_RELATION_OPTIONS), horizontal=True, key="library-marks"))
    tracks = _marked_tracks(context, account, _RELATION_OPTIONS[label])
    if not tracks:
        st.info(_NO_FAVORITES)
        return
    st.caption(f"Your {len(tracks)} most recent, newest first.")
    render_tracks(tracks, context, "favorites")


def _render_artists(context: JamendoContext, account: Account) -> None:
    """Show the artists the user follows and their newest tracks.

    Args:
        context: Client id and audio format.
        account: The logged-in user.
    """
    artists = followed_artists(context, account)
    if not artists:
        st.info(_NO_ARTISTS)
        return
    names = [artist.name for artist in artists]
    hidden = len(names) - _NAMES_SHOWN
    listed = ", ".join(names[:_NAMES_SHOWN]) + (f" and {hidden} more" if hidden > 0 else "")
    st.caption(f"You follow {listed}.")
    st.subheader("New from artists you follow")
    query = TrackQuery(
        page=context.page(_NEW_RELEASES_LIMIT, order="releasedate_desc"),
        artist_ids=tuple(artist.id for artist in artists[:MAX_ARTIST_FILTER]),
    )
    tracks = context.fetch_once(
        f"{LIBRARY_PREFIX}new-releases:{context.audio_format}",
        lambda client: client.search_tracks(query).tracks,
    )
    render_tracks(tracks, context, "new-releases")


def _render_saved_albums(context: JamendoContext, account: Account) -> None:
    """Show the albums the user saved.

    Args:
        context: Client id and audio format.
        account: The logged-in user.
    """
    albums = context.fetch_once(
        f"{LIBRARY_PREFIX}albums",
        lambda client: client.saved_albums(account.token.access_token),
    )
    if not albums:
        st.info(_NO_ALBUMS)
        return
    for index, album in enumerate(albums):
        render_album(album, context, f"my-album-{index}", can_save=False)


def _render_playlists(context: JamendoContext, account: Account) -> None:
    """Show the playlists the user made.

    Args:
        context: Client id and audio format.
        account: The logged-in user.
    """
    playlists = context.fetch_once(
        f"{LIBRARY_PREFIX}playlists",
        lambda client: client.user_playlists(account.user.id),
    )
    if not playlists:
        st.info(_NO_PLAYLISTS)
        return
    for index, playlist in enumerate(playlists):
        render_playlist(playlist, context, f"my-playlist-{index}")
