# Copyright (C) 2026 Antoni Kucharski
"""Streamlit entry point."""

from __future__ import annotations

import streamlit as st

from music_genre_classification.account_view import account_sidebar, read_setting, render_library
from music_genre_classification.analysis_view import MODEL_KEY, NO_MODELS
from music_genre_classification.classifiers.registry import available_models
from music_genre_classification.search_view import render_album_search, render_track_search
from music_genre_classification.track_view import JamendoContext
from music_genre_classification.upload_view import TABS_KEY, UPLOAD_TAB, render_upload

_CLIENT_ID_SETTING = "JAMENDO_CLIENT_ID"
_TABS = (UPLOAD_TAB, "Jamendo tracks", "Jamendo albums", "My Jamendo")
_CLIENT_ID_HELP = (
    "Add a Jamendo client id to search tracks. Set `JAMENDO_CLIENT_ID` in the "
    "environment or in `.streamlit/secrets.toml`. "
    "Create one at [devportal.jamendo.com](https://devportal.jamendo.com/)."
)


def _model_picker() -> None:
    """Show the model selector in the sidebar, or explain how to get a model."""
    names = available_models()
    if not names:
        st.sidebar.warning(NO_MODELS)
        return
    st.sidebar.selectbox("Model", names, key=MODEL_KEY)


def _render_tabs(client_id: str | None) -> None:
    """Show the upload tab and the Jamendo tabs.

    The upload and track search tabs always run so that their inputs survive switching tabs;
    the album and library tabs only run while open, because they call Jamendo. Tracking the
    open tab lets a Jamendo track open the Upload tab.

    Args:
        client_id: Jamendo client id, or None when it is not configured.
    """
    account = None if client_id is None else account_sidebar(client_id)
    upload_tab, tracks_tab, albums_tab, library_tab = st.tabs(
        _TABS, key=TABS_KEY, on_change="rerun"
    )
    with upload_tab:
        render_upload()
    with tracks_tab:
        if client_id is None:
            st.info(_CLIENT_ID_HELP)
        else:
            render_track_search(client_id, account)
    for tab, render in ((albums_tab, render_album_search), (library_tab, render_library)):
        if not tab.open:
            continue
        with tab:
            if client_id is None:
                st.info(_CLIENT_ID_HELP)
            else:
                render(JamendoContext(client_id=client_id, account=account))


st.set_page_config(page_title="Music Genre Classification")
st.title("Music Genre Classification")

_model_picker()
_render_tabs(read_setting(_CLIENT_ID_SETTING))
