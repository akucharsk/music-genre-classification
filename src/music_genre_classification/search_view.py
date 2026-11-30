# Copyright (C) 2026 Antoni Kucharski
"""Streamlit track and album search on Jamendo."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import streamlit as st

from music_genre_classification.account_view import followed_artists
from music_genre_classification.jamendo import (
    MAX_ARTIST_FILTER,
    MAX_DURATION_SECONDS,
    AcousticElectric,
    AlbumPage,
    AlbumQuery,
    AudioFormat,
    Gender,
    JamendoError,
    PageRequest,
    RangeFilters,
    SoundFilters,
    Speed,
    TagMode,
    TextFilters,
    TrackPage,
    TrackQuery,
    VocalInstrumental,
)
from music_genre_classification.track_view import (
    JamendoContext,
    open_client,
    page_buttons,
    page_label,
    render_album,
    render_tracks,
)

if TYPE_CHECKING:
    from music_genre_classification.jamendo_auth import Account

_PAGE_SIZES = (10, 20, 50)
_QUERY_KEY = "jamendo_query"
_ALBUM_QUERY_KEY = "jamendo_album_query"
_SEARCH_FORM_KEY = "jamendo-search"
_ALBUM_FORM_KEY = "jamendo-albums"
_TRACKS_INTRO = (
    "Search Jamendo tracks, play them in the browser, download them when the artist allows it, "
    "or send them to the Upload tab to classify their genre."
)
_ALBUMS_INTRO = (
    "Browse Jamendo albums and open one to play, download, or send its tracks to analysis."
)
_FOLLOWS_NOBODY = "You don't follow any artists on Jamendo yet."
_FROM_ALBUMS = (
    "Jamendo's track search is not returning results right now, so these tracks come from "
    "albums matching your search, one track per album. The count below is of albums."
)
_GENRES = (
    "ambient",
    "blues",
    "classical",
    "country",
    "disco",
    "electronic",
    "folk",
    "funk",
    "hiphop",
    "jazz",
    "latin",
    "lounge",
    "metal",
    "pop",
    "punk",
    "reggae",
    "relaxation",
    "rock",
    "soundtrack",
    "world",
)
_TAG_MODES: dict[str, TagMode] = {"Match all": "all", "Match any": "any"}
_VOCAL_OPTIONS: dict[str, VocalInstrumental | None] = {
    "Any vocals": None,
    "Vocal": "vocal",
    "Instrumental": "instrumental",
}
_ACOUSTIC_OPTIONS: dict[str, AcousticElectric | None] = {
    "Any acoustics": None,
    "Acoustic": "acoustic",
    "Electric": "electric",
}
_GENDER_OPTIONS: dict[str, Gender | None] = {
    "Any singer": None,
    "Female": "female",
    "Male": "male",
}
_SPEED_OPTIONS: dict[str, Speed] = {
    "Very slow": "verylow",
    "Slow": "low",
    "Medium": "medium",
    "Fast": "high",
    "Very fast": "veryhigh",
}
_ORDER_OPTIONS: dict[str, str] = {
    "Relevance": "relevance",
    "Popularity": "popularity_total",
    "Listens": "listens_total",
    "Downloads": "downloads_total",
    "Newest": "releasedate_desc",
    "Longest": "duration_desc",
    "Track name": "name",
}
_ALBUM_ORDER_OPTIONS: dict[str, str] = {
    "Popularity": "popularity_total",
    "Popular this month": "popularity_month",
    "Popular this week": "popularity_week",
    "Newest": "releasedate_desc",
    "Album name": "name",
    "Artist name": "artist_name",
}
_FORMAT_OPTIONS: dict[str, AudioFormat] = {
    "MP3": "mp32",
    "MP3 (smaller)": "mp31",
    "OGG": "ogg",
    "FLAC": "flac",
}


def render_track_search(client_id: str, account: Account | None) -> None:
    """Show the track search form and the results of the last submitted query.

    Args:
        client_id: Jamendo client id.
        account: The logged-in user, or None when nobody is logged in.
    """
    st.write(_TRACKS_INTRO)
    context = JamendoContext(client_id=client_id, account=account)
    submitted = _search_form(personal=account is not None)
    if submitted is not None:
        query, only_followed = submitted
        chosen = _limit_to_followed(query, context) if only_followed else query
        if chosen is not None:
            st.session_state[_QUERY_KEY] = chosen
    stored = st.session_state.get(_QUERY_KEY)
    if isinstance(stored, TrackQuery):
        _show_results(replace(context, audio_format=stored.page.audio_format), stored)


def render_album_search(context: JamendoContext) -> None:
    """Show the album search form and the results of the last submitted query.

    Args:
        context: Client id, audio format, and logged-in user.
    """
    st.write(_ALBUMS_INTRO)
    submitted = _album_form()
    if submitted is not None:
        st.session_state[_ALBUM_QUERY_KEY] = submitted
    stored = st.session_state.get(_ALBUM_QUERY_KEY)
    if isinstance(stored, AlbumQuery):
        _show_albums(context, stored)


def _search_form(*, personal: bool) -> tuple[TrackQuery, bool] | None:
    """Show the track search form.

    Args:
        personal: Whether a user is logged in, which adds the followed-artists filter.

    Returns:
        The query and whether to limit it to followed artists when the user submits the form,
        otherwise None.
    """
    with st.form(_SEARCH_FORM_KEY):
        search_text = st.text_input("Search", placeholder="Track, artist, album, or tag")
        only_followed = personal and st.checkbox(
            "Only artists I follow",
            help="Limit the search to the artists you follow on Jamendo.",
        )
        with st.expander("Filters"):
            artist, tags, tag_mode, language = _text_filter_inputs()
            sound = _sound_filter_inputs()
            span = _span_filter_inputs()
            page = _page_inputs()
        submitted = st.form_submit_button("Search")
    if not submitted:
        return None
    text = TextFilters(
        text=search_text,
        artist=artist,
        language=language,
        tags=tags,
        tag_mode=tag_mode,
    )
    return TrackQuery(text=text, sound=sound, span=span, page=page), only_followed


def _limit_to_followed(query: TrackQuery, context: JamendoContext) -> TrackQuery | None:
    """Restrict a query to the artists the logged-in user follows.

    Args:
        query: Query to restrict.
        context: Client id and logged-in user.

    Returns:
        The restricted query, or None when the user follows nobody or loading failed.
    """
    if context.account is None:
        return query
    try:
        artists = followed_artists(context.client_id, context.account)
    except JamendoError as error:
        st.error(str(error))
        return None
    if not artists:
        st.warning(_FOLLOWS_NOBODY)
        return None
    ids = tuple(artist.id for artist in artists[:MAX_ARTIST_FILTER])
    return replace(query, artist_ids=ids)


def _text_filter_inputs() -> tuple[str, tuple[str, ...], TagMode, str]:
    """Show the artist, genre, and language inputs.

    Returns:
        The artist, selected genres, genre match mode, and lyrics language.
    """
    artist = st.text_input("Artist")
    selected = st.multiselect("Genres", _GENRES)
    tags = tuple(str(tag) for tag in selected)
    match_label = str(
        st.radio(
            "Genre match",
            list(_TAG_MODES),
            horizontal=True,
            help="Match all selected genres, or any of them.",
        ),
    )
    language = st.text_input("Lyrics language", placeholder="en")
    return artist, tags, _TAG_MODES[match_label], language


def _sound_filter_inputs() -> SoundFilters:
    """Show the vocals, acoustics, singer, and speed inputs.

    Returns:
        The selected sound filters.
    """
    vocal_label = str(st.selectbox("Vocals", list(_VOCAL_OPTIONS)))
    acoustic_label = str(st.selectbox("Acoustics", list(_ACOUSTIC_OPTIONS)))
    gender_label = str(st.selectbox("Singer", list(_GENDER_OPTIONS)))
    selected = st.multiselect("Speed", list(_SPEED_OPTIONS))
    speeds = tuple(_SPEED_OPTIONS[str(label)] for label in selected)
    return SoundFilters(
        vocal_instrumental=_VOCAL_OPTIONS[vocal_label],
        acoustic_electric=_ACOUSTIC_OPTIONS[acoustic_label],
        gender=_GENDER_OPTIONS[gender_label],
        speeds=speeds,
    )


def _span_filter_inputs() -> RangeFilters:
    """Show the featured and duration inputs.

    Returns:
        The selected range filters.
    """
    featured = st.checkbox("Featured tracks only")
    duration_min = st.number_input(
        "Minimum duration (seconds)",
        min_value=0,
        max_value=MAX_DURATION_SECONDS,
        value=None,
        step=1,
        placeholder="Any",
    )
    duration_max = st.number_input(
        "Maximum duration (seconds)",
        min_value=0,
        max_value=MAX_DURATION_SECONDS,
        value=None,
        step=1,
        placeholder="Any",
    )
    return RangeFilters(
        featured=featured,
        duration_min=duration_min,
        duration_max=duration_max,
    )


def _page_inputs() -> PageRequest:
    """Show the sort, audio format, and page size inputs.

    Returns:
        The selected page request.
    """
    order_label = str(st.selectbox("Sort", list(_ORDER_OPTIONS)))
    format_label = str(st.selectbox("Audio format", list(_FORMAT_OPTIONS)))
    limit = int(st.selectbox("Tracks per page", _PAGE_SIZES))
    return PageRequest(
        order=_ORDER_OPTIONS[order_label],
        audio_format=_FORMAT_OPTIONS[format_label],
        limit=limit,
    )


def _show_results(context: JamendoContext, query: TrackQuery) -> None:
    """Search Jamendo and show the matching tracks.

    Args:
        context: Client id, audio format, and logged-in user.
        query: Search to run.
    """
    try:
        page = _fetch_page(context.client_id, query)
    except JamendoError as exc:
        st.error(str(exc))
        return
    if page.from_albums:
        _explain_album_results(page)
    if page.total <= 0:
        st.info("No tracks matched those filters.")
        return
    st.caption(page_label(page.offset, len(page.tracks), page.total))
    offset = page_buttons(page.offset, page.limit, page.total, "tracks")
    if offset is not None:
        st.session_state[_QUERY_KEY] = query.page_at(offset)
        st.rerun()
    if not page.tracks:
        st.info("No tracks on this page.")
        return
    render_tracks(page.tracks, context, f"search-{page.offset}")


def _explain_album_results(page: TrackPage) -> None:
    """Say that a page of tracks was built from albums, and which filters were left out.

    Args:
        page: Page of tracks taken from albums.
    """
    st.warning(_FROM_ALBUMS)
    if page.skipped_filters:
        st.caption(f"Not applied: {', '.join(page.skipped_filters)}.")


def _fetch_page(client_id: str, query: TrackQuery) -> TrackPage:
    """Fetch one page of track results while showing a spinner.

    Args:
        client_id: Jamendo client id.
        query: Search to run.

    Returns:
        The requested page of tracks.
    """
    with st.spinner("Searching Jamendo"), open_client(client_id) as client:
        return client.search_tracks(query)


def _album_form() -> AlbumQuery | None:
    """Show the album search form.

    Returns:
        A query when the user submits the form, otherwise None.
    """
    with st.form(_ALBUM_FORM_KEY):
        name = st.text_input("Album", placeholder="Words in the album name", key="album-name")
        artist = st.text_input("Album artist", key="album-artist")
        order_label = str(st.selectbox("Sort", list(_ALBUM_ORDER_OPTIONS), key="album-order"))
        limit = int(st.selectbox("Albums per page", _PAGE_SIZES, key="album-limit"))
        submitted = st.form_submit_button("Search albums")
    if not submitted:
        return None
    return AlbumQuery(
        name=name, artist=artist, order=_ALBUM_ORDER_OPTIONS[order_label], limit=limit
    )


def _show_albums(context: JamendoContext, query: AlbumQuery) -> None:
    """Search Jamendo albums and show the matching ones.

    Args:
        context: Client id, audio format, and logged-in user.
        query: Search to run.
    """
    try:
        page = _fetch_albums(context.client_id, query)
    except JamendoError as exc:
        st.error(str(exc))
        return
    if page.total <= 0:
        st.info("No albums matched.")
        return
    st.caption(page_label(page.offset, len(page.albums), page.total))
    offset = page_buttons(page.offset, page.limit, page.total, "albums")
    if offset is not None:
        st.session_state[_ALBUM_QUERY_KEY] = query.page_at(offset)
        st.rerun()
    for index, album in enumerate(page.albums):
        render_album(album, context, f"albums-{page.offset}-{index}")


def _fetch_albums(client_id: str, query: AlbumQuery) -> AlbumPage:
    """Fetch one page of album results while showing a spinner.

    Args:
        client_id: Jamendo client id.
        query: Search to run.

    Returns:
        The requested page of albums.
    """
    with st.spinner("Searching Jamendo albums"), open_client(client_id) as client:
        return client.search_albums(query)
