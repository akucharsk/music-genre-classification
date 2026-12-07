# Copyright (C) 2026 Antoni Kucharski
"""Streamlit entry point: the sidebar and the app's tabs.

Run with ``music-genre-classification``, or with ``streamlit run`` on this file.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import streamlit as st

from music_genre_classification.ui.analysis import render_model_picker
from music_genre_classification.ui.jamendo.context import JamendoContext
from music_genre_classification.ui.jamendo.library import render_library
from music_genre_classification.ui.jamendo.login import render_account_sidebar
from music_genre_classification.ui.jamendo.search import render_album_search, render_track_search
from music_genre_classification.ui.settings import read_setting
from music_genre_classification.ui.upload import TABS_KEY, UPLOAD_TAB, render_upload

if TYPE_CHECKING:
    from collections.abc import Callable

_TITLE = "Music Genre Classification"
_CLIENT_ID_SETTING = "JAMENDO_CLIENT_ID"
_TABS = (UPLOAD_TAB, "Jamendo tracks", "Jamendo albums", "My Jamendo")
_CLIENT_ID_HELP = (
    "Add a Jamendo client id to search tracks. Set `JAMENDO_CLIENT_ID` in the "
    "environment or in `.streamlit/secrets.toml`. "
    "Create one at [devportal.jamendo.com](https://devportal.jamendo.com/)."
)


def _render_tabs(client_id: str | None) -> None:
    """Show the upload tab and the Jamendo tabs.

    The upload and track search tabs always run so that their inputs survive switching tabs;
    the album and library tabs only run while open, because they call Jamendo. Tracking the
    open tab lets a Jamendo track open the Upload tab.

    Args:
        client_id: Jamendo client id, or None when it is not configured.
    """
    context = (
        None
        if client_id is None
        else JamendoContext(client_id, account=render_account_sidebar(client_id))
    )
    upload_tab, tracks_tab, albums_tab, library_tab = st.tabs(
        _TABS, key=TABS_KEY, on_change="rerun"
    )
    with upload_tab:
        render_upload()
    with tracks_tab:
        _render_jamendo_tab(context, render_track_search)
    for tab, render in ((albums_tab, render_album_search), (library_tab, render_library)):
        if tab.open:
            with tab:
                _render_jamendo_tab(context, render)


def _render_jamendo_tab(
    context: JamendoContext | None, render: Callable[[JamendoContext], None]
) -> None:
    """Show a Jamendo tab, or explain how to configure Jamendo.

    Args:
        context: Client id and logged-in user, or None when no client id is configured.
        render: Function that shows the tab's content.
    """
    if context is None:
        st.info(_CLIENT_ID_HELP)
    else:
        render(context)


st.set_page_config(page_title=_TITLE)
st.title(_TITLE)

render_model_picker()
_render_tabs(read_setting(_CLIENT_ID_SETTING))
