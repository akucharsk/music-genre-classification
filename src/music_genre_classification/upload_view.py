# Copyright (C) 2026 Antoni Kucharski
"""Streamlit Upload tab, which analyzes an uploaded file or a track sent from Jamendo."""

from __future__ import annotations

import streamlit as st

from music_genre_classification.analysis_view import ANALYZE_LABEL, render_analysis
from music_genre_classification.jamendo import TrackAudio

_AUDIO_EXTENSIONS = ("wav", "mp3", "ogg", "flac", "m4a", "aac")
_UPLOAD_INTRO = (
    "Upload an audio file to classify its genre, or send a track here from a Jamendo tab."
)
UPLOAD_TAB = "Upload"
TABS_KEY = "main-tabs"
_UPLOAD_KEY = "upload"
_UPLOAD_GENERATION_KEY = "upload_generation"
_SENT_TRACK_KEY = "sent_track"
_ANALYZED_KEY = "analyzed"


def render_upload() -> None:
    """Show the local audio file picker, then the uploaded file or the track sent from Jamendo."""
    st.write(_UPLOAD_INTRO)
    audio_file = st.file_uploader(
        "Audio file",
        type=_AUDIO_EXTENSIONS,
        help="Accepted formats: WAV, MP3, OGG, FLAC, M4A, and AAC.",
        key=_uploader_key(),
        on_change=_take_new_upload,
    )
    sent = sent_track()
    if sent is not None:
        _render_loaded_audio(sent.data, sent.mime, sent.file_name, sent.track.genres)
    elif audio_file is not None:
        _render_loaded_audio(audio_file.getvalue(), audio_file.type, audio_file.name)


def sent_track() -> TrackAudio | None:
    """Return the Jamendo track loaded into the Upload tab.

    Returns:
        The track and its audio, or None when the Upload tab holds an uploaded file or nothing.
    """
    sent = st.session_state.get(_SENT_TRACK_KEY)
    return sent if isinstance(sent, TrackAudio) else None


def load_sent_track(sent: TrackAudio) -> None:
    """Put a Jamendo track in the Upload tab in place of any uploaded file and analysis.

    Args:
        sent: The track and its audio.
    """
    st.session_state[_SENT_TRACK_KEY] = sent
    st.session_state[_UPLOAD_GENERATION_KEY] = st.session_state.get(_UPLOAD_GENERATION_KEY, 0) + 1
    st.session_state.pop(_ANALYZED_KEY, None)


def open_upload_tab() -> None:
    """Switch to the Upload tab; as a button callback it runs before the tabs are drawn."""
    st.session_state[TABS_KEY] = UPLOAD_TAB


def _render_loaded_audio(audio: bytes, mime: str, name: str, tags: tuple[str, ...] = ()) -> None:
    """Show a player for the audio waiting to be analyzed, its analysis button, and the analysis.

    The analysis stays on the page until other audio takes this one's place, because switching
    tabs reruns the app.

    Args:
        audio: Raw bytes of an audio file.
        mime: MIME type of the audio.
        name: File name shown under the player.
        tags: Genre tags the audio's source gives for it, shown next to the prediction.
    """
    st.audio(audio, format=mime)
    st.caption(name)
    if st.button(ANALYZE_LABEL, key="analyze-upload"):
        st.session_state[_ANALYZED_KEY] = True
    if st.session_state.get(_ANALYZED_KEY):
        render_analysis(audio, "upload", tags)


def _uploader_key() -> str:
    """Return the file picker's key, which changes whenever a Jamendo track replaces the upload.

    Streamlit cannot clear a file picker in place, so a new key gives an empty one.

    Returns:
        The widget key of the file picker.
    """
    return f"{_UPLOAD_KEY}-{st.session_state.get(_UPLOAD_GENERATION_KEY, 0)}"


def _take_new_upload() -> None:
    """Let a newly picked file replace the Jamendo track and the analysis in the Upload tab."""
    st.session_state.pop(_SENT_TRACK_KEY, None)
    st.session_state.pop(_ANALYZED_KEY, None)
