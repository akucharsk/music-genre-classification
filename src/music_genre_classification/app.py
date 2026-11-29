# Copyright (C) 2026 Antoni Kucharski
"""Streamlit entry point."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from music_genre_classification.classifiers.registry import (
    CLASSIFIERS,
    available_models,
    model_path,
)
from music_genre_classification.data_preprocessing import (
    AudioError,
    MfccConfig,
    extract_audio_mfcc,
)
from music_genre_classification.jamendo import (
    MAX_DURATION_SECONDS,
    AcousticElectric,
    AudioFormat,
    Gender,
    JamendoClient,
    JamendoError,
    PageRequest,
    RangeFilters,
    SoundFilters,
    Speed,
    TagMode,
    TextFilters,
    Track,
    TrackAudio,
    TrackPage,
    TrackQuery,
    VocalInstrumental,
    audio_mime,
    configured_client_id,
    download_audio,
    download_filename,
    download_track,
    is_jamendo_media_url,
)
from music_genre_classification.prediction import predict_track
from music_genre_classification.results import mfcc_image, render_prediction

if TYPE_CHECKING:
    from music_genre_classification.classifiers.base import GenreClassifier

AUDIO_EXTENSIONS = ("wav", "mp3", "ogg", "flac", "m4a", "aac")
PAGE_SIZES = (10, 20, 50)
SECONDS_PER_MINUTE = 60
MFCC_CONFIG = MfccConfig()
ANALYZE_LABEL = "Analyze"
DECODE_ERROR = "Could not read this audio file."
TOO_SHORT = "The audio is shorter than one segment, nothing to analyze."
MODEL_KEY = "model"
MAX_ANALYSIS_SECONDS = 300
NO_MODELS = (
    "No trained models found in `models/`. Train one with `make train-svm`, `make train-cnn` or "
    "`make train-transformer`, or copy existing weights with `make import-weights`."
)
MODEL_ERROR = "Could not load the selected model."
QUERY_KEY = "jamendo_query"
SEARCH_FORM_KEY = "jamendo-search"
CLIENT_ID_SETTING = "JAMENDO_CLIENT_ID"
CLIENT_ID_HELP = (
    "Add a Jamendo client id to search tracks. Set `JAMENDO_CLIENT_ID` in the "
    "environment or in `.streamlit/secrets.toml`. "
    "Create one at [devportal.jamendo.com](https://devportal.jamendo.com/)."
)
JAMENDO_INTRO = (
    "Search Jamendo tracks, play them in the browser, download them when the artist allows it, "
    "or send them to the Upload tab to classify their genre."
)
UPLOAD_INTRO = (
    "Upload an audio file to classify its genre, or send a track here from the Jamendo tab."
)
UPLOAD_KEY = "upload"
UPLOAD_GENERATION_KEY = "upload_generation"
SENT_TRACK_KEY = "sent_track"
SEND_LABEL = "Send to analysis"
SEND_HELP = "Load this track into the Upload tab and analyze it there like an uploaded file."
OPEN_UPLOAD_LABEL = "Open in the Upload tab"
OPEN_UPLOAD_HELP = "This track is loaded in the Upload tab. Go there to analyze it."
UPLOAD_TAB = "Upload"
JAMENDO_TAB = "Jamendo"
TABS_KEY = "tab"
ANALYZED_KEY = "analyzed"
FEATURE_CACHE_SIZE = 8
GENRES = (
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
TAG_MODES: dict[str, TagMode] = {"Match all": "all", "Match any": "any"}
VOCAL_OPTIONS: dict[str, VocalInstrumental | None] = {
    "Any vocals": None,
    "Vocal": "vocal",
    "Instrumental": "instrumental",
}
ACOUSTIC_OPTIONS: dict[str, AcousticElectric | None] = {
    "Any acoustics": None,
    "Acoustic": "acoustic",
    "Electric": "electric",
}
GENDER_OPTIONS: dict[str, Gender | None] = {
    "Any singer": None,
    "Female": "female",
    "Male": "male",
}
SPEED_OPTIONS: dict[str, Speed] = {
    "Very slow": "verylow",
    "Slow": "low",
    "Medium": "medium",
    "Fast": "high",
    "Very fast": "veryhigh",
}
ORDER_OPTIONS: dict[str, str] = {
    "Relevance": "relevance",
    "Popularity": "popularity_total",
    "Listens": "listens_total",
    "Downloads": "downloads_total",
    "Newest": "releasedate_desc",
    "Longest": "duration_desc",
    "Track name": "name",
}
FORMAT_OPTIONS: dict[str, AudioFormat] = {
    "MP3": "mp32",
    "MP3 (smaller)": "mp31",
    "OGG": "ogg",
    "FLAC": "flac",
}


def _render_upload() -> None:
    """Show the local audio file picker, then the uploaded file or the track sent from Jamendo."""
    st.write(UPLOAD_INTRO)
    audio_file = st.file_uploader(
        "Audio file",
        type=AUDIO_EXTENSIONS,
        help="Accepted formats: WAV, MP3, OGG, FLAC, M4A, and AAC.",
        key=_uploader_key(),
        on_change=_take_new_upload,
    )
    sent = _sent_track()
    if sent is not None:
        _render_loaded_audio(sent.data, sent.mime, sent.file_name, sent.track.genres)
    elif audio_file is not None:
        _render_loaded_audio(audio_file.getvalue(), audio_file.type, audio_file.name)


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
        st.session_state[ANALYZED_KEY] = True
    if st.session_state.get(ANALYZED_KEY):
        _render_analysis(audio, "upload", tags)


def _uploader_key() -> str:
    """Return the file picker's key, which changes whenever a Jamendo track replaces the upload.

    Streamlit cannot clear a file picker in place, so a new key gives an empty one.

    Returns:
        The widget key of the file picker.
    """
    return f"{UPLOAD_KEY}-{st.session_state.get(UPLOAD_GENERATION_KEY, 0)}"


def _sent_track() -> TrackAudio | None:
    """Return the Jamendo track loaded into the Upload tab.

    Returns:
        The track and its audio, or None when the Upload tab holds an uploaded file or nothing.
    """
    sent = st.session_state.get(SENT_TRACK_KEY)
    return sent if isinstance(sent, TrackAudio) else None


def _take_new_upload() -> None:
    """Let a newly picked file replace the Jamendo track and the analysis in the Upload tab."""
    st.session_state.pop(SENT_TRACK_KEY, None)
    st.session_state.pop(ANALYZED_KEY, None)


def _model_picker() -> None:
    """Show the model selector in the sidebar, or explain how to get a model."""
    names = available_models()
    if not names:
        st.sidebar.warning(NO_MODELS)
        return
    st.sidebar.selectbox("Model", names, key=MODEL_KEY)


@st.cache_resource
def _load_classifier(name: str) -> GenreClassifier:
    """Load a trained classifier once and keep it between reruns.

    Args:
        name: Classifier name, one of the registered classifiers.

    Returns:
        The trained classifier.
    """
    return CLASSIFIERS[name].load(model_path(name))


@st.cache_data(max_entries=FEATURE_CACHE_SIZE, show_spinner=False)
def _segments(audio: bytes) -> list[list[list[float]]]:
    """Extract MFCC segments once per recording, so reruns do not decode it again.

    Args:
        audio: Raw bytes of an audio file.

    Returns:
        One MFCC matrix (frames by coefficients) per segment of the first minutes.
    """
    return extract_audio_mfcc(audio, MFCC_CONFIG, max_seconds=MAX_ANALYSIS_SECONDS)


def _render_analysis(audio: bytes, key: str, tags: tuple[str, ...] = ()) -> None:
    """Classify the audio with the selected model and show the results.

    Args:
        audio: Raw bytes of an audio file.
        key: Unique suffix for the widget keys of this analysis.
        tags: Genre tags the audio's source gives for it, shown next to the prediction.
    """
    name = st.session_state.get(MODEL_KEY)
    if not isinstance(name, str):
        st.warning(NO_MODELS)
        return
    with st.spinner("Analyzing..."):
        try:
            segments = _segments(audio)
        except AudioError:
            st.error(DECODE_ERROR)
            return
        if not segments:
            st.warning(TOO_SHORT)
            return
        try:
            prediction = predict_track(_load_classifier(name), segments)
        except (OSError, RuntimeError, KeyError, ValueError):
            st.error(MODEL_ERROR)
            return
    st.caption(
        f"{len(segments)} segments of {prediction.segment_seconds:.0f} s classified by the "
        f"{name} model (first {MAX_ANALYSIS_SECONDS // SECONDS_PER_MINUTE} minutes at most)."
    )
    render_prediction(prediction, tags, key)
    with st.expander("MFCC features"):
        st.image(mfcc_image(segments), width="stretch", caption="MFCC over time")


def _render_jamendo() -> None:
    """Show Jamendo search, playback, and download."""
    st.write(JAMENDO_INTRO)
    client_id = _client_id()
    if client_id is None:
        st.info(CLIENT_ID_HELP)
        return
    _run_search(client_id)


def _client_id() -> str | None:
    """Find the configured Jamendo client id.

    Returns:
        The client id from the environment or Streamlit secrets, or None when unset.
    """
    return configured_client_id(os.environ.get(CLIENT_ID_SETTING), _secret_client_id())


def _secret_client_id() -> object:
    """Read the client id from Streamlit secrets.

    Returns:
        The secret value, or None when secrets or the key are missing.
    """
    try:
        return st.secrets[CLIENT_ID_SETTING]
    except (KeyError, StreamlitSecretNotFoundError):
        return None


def _run_search(client_id: str) -> None:
    """Show the search form and the results of the last submitted query.

    Args:
        client_id: Jamendo client id.
    """
    submitted = _search_form()
    if submitted is not None:
        st.session_state[QUERY_KEY] = submitted
    stored = st.session_state.get(QUERY_KEY)
    if isinstance(stored, TrackQuery):
        _show_results(client_id, stored)


def _search_form() -> TrackQuery | None:
    """Show the search form.

    Returns:
        A query when the user submits the form, otherwise None.
    """
    with st.form(SEARCH_FORM_KEY):
        search_text = st.text_input("Search", placeholder="Track, artist, album, or tag")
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
    return TrackQuery(text=text, sound=sound, span=span, page=page)


def _text_filter_inputs() -> tuple[str, tuple[str, ...], TagMode, str]:
    """Show the artist, genre, and language inputs.

    Returns:
        The artist, selected genres, genre match mode, and lyrics language.
    """
    artist = st.text_input("Artist")
    selected = st.multiselect("Genres", GENRES)
    tags = tuple(str(tag) for tag in selected)
    match_label = str(
        st.radio(
            "Genre match",
            list(TAG_MODES),
            horizontal=True,
            help="Match all selected genres, or any of them.",
        ),
    )
    language = st.text_input("Lyrics language", placeholder="en")
    return artist, tags, TAG_MODES[match_label], language


def _sound_filter_inputs() -> SoundFilters:
    """Show the vocals, acoustics, singer, and speed inputs.

    Returns:
        The selected sound filters.
    """
    vocal_label = str(st.selectbox("Vocals", list(VOCAL_OPTIONS)))
    acoustic_label = str(st.selectbox("Acoustics", list(ACOUSTIC_OPTIONS)))
    gender_label = str(st.selectbox("Singer", list(GENDER_OPTIONS)))
    selected = st.multiselect("Speed", list(SPEED_OPTIONS))
    speeds = tuple(SPEED_OPTIONS[str(label)] for label in selected)
    return SoundFilters(
        vocal_instrumental=VOCAL_OPTIONS[vocal_label],
        acoustic_electric=ACOUSTIC_OPTIONS[acoustic_label],
        gender=GENDER_OPTIONS[gender_label],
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
    order_label = str(st.selectbox("Sort", list(ORDER_OPTIONS)))
    format_label = str(st.selectbox("Audio format", list(FORMAT_OPTIONS)))
    limit = int(st.selectbox("Tracks per page", PAGE_SIZES))
    return PageRequest(
        order=ORDER_OPTIONS[order_label],
        audio_format=FORMAT_OPTIONS[format_label],
        limit=limit,
    )


def _show_results(client_id: str, query: TrackQuery) -> None:
    """Search Jamendo and show the matching tracks.

    Args:
        client_id: Jamendo client id.
        query: Search to run.
    """
    try:
        page = _fetch_page(client_id, query)
    except JamendoError as exc:
        st.error(str(exc))
        return
    if page.total <= 0:
        st.info("No tracks matched those filters.")
        return
    _turn_page(query, page)
    if not page.tracks:
        st.info("No tracks on this page.")
        return
    _render_tracks(client_id, page, query.page.audio_format)


def _fetch_page(client_id: str, query: TrackQuery) -> TrackPage:
    """Fetch one page of results while showing a spinner.

    Args:
        client_id: Jamendo client id.
        query: Search to run.

    Returns:
        The requested page of tracks.
    """
    with st.spinner("Searching Jamendo"), JamendoClient(client_id) as client:
        return client.search_tracks(query)


def _turn_page(query: TrackQuery, page: TrackPage) -> None:
    """Show the page position and switch pages when a paging button is pressed.

    Args:
        query: Query that produced the page.
        page: Page currently shown.
    """
    st.caption(_page_label(page))
    updated = _page_controls(query, page)
    if updated is not None:
        st.session_state[QUERY_KEY] = updated
        st.rerun()


def _page_label(page: TrackPage) -> str:
    """Describe the range of tracks on a page.

    Args:
        page: Page to describe.

    Returns:
        Text such as ``1-10 of 42``.
    """
    if not page.tracks:
        return f"0 of {page.total}"
    start = page.offset + 1
    end = page.offset + len(page.tracks)
    return f"{start}-{end} of {page.total}"


def _page_controls(query: TrackQuery, page: TrackPage) -> TrackQuery | None:
    """Show the previous and next buttons.

    Args:
        query: Query that produced the page.
        page: Page currently shown.

    Returns:
        The query for the requested page, or None when no button was pressed.
    """
    previous_column, next_column = st.columns(2)
    with previous_column:
        previous = st.button("Previous page", disabled=page.offset <= 0)
    with next_column:
        nxt = st.button("Next page", disabled=page.offset + page.limit >= page.total)
    if previous:
        return query.page_at(max(page.offset - page.limit, 0))
    if nxt:
        return query.page_at(page.offset + page.limit)
    return None


def _render_tracks(client_id: str, page: TrackPage, audio_format: str) -> None:
    """Show every track on a page.

    Args:
        client_id: Jamendo client id.
        page: Page to show.
        audio_format: Jamendo audio format code of the playback and downloads.
    """
    for index, track in enumerate(page.tracks):
        _render_track(client_id, track, audio_format, f"{page.offset}-{index}")


def _render_track(client_id: str, track: Track, audio_format: str, key: str) -> None:
    """Show one track in a bordered container, with its cover when available.

    Args:
        client_id: Jamendo client id.
        track: Track to show.
        audio_format: Jamendo audio format code of the playback and download.
        key: Unique suffix for the widget keys of this track.
    """
    with st.container(border=True):
        if is_jamendo_media_url(track.image_url):
            artwork, details = st.columns((1, 4))
            with artwork:
                st.image(track.image_url, width="stretch", alt=track.name)
            with details:
                _render_track_details(client_id, track, audio_format, key)
            return
        _render_track_details(client_id, track, audio_format, key)


def _render_track_details(client_id: str, track: Track, audio_format: str, key: str) -> None:
    """Show the title, player, buttons, and license of a track.

    Args:
        client_id: Jamendo client id.
        track: Track to show.
        audio_format: Jamendo audio format code of the playback and download.
        key: Unique suffix for the widget keys of this track.
    """
    st.text(track.name)
    st.caption(_summary(track))
    _render_player(track, audio_format)
    _render_download(client_id, track, audio_format, key)
    _render_send(client_id, track, audio_format, key)
    if track.license_url:
        st.caption(f"License: {track.license_url}")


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
    minutes, seconds = divmod(max(duration, 0), SECONDS_PER_MINUTE)
    return f"{minutes}:{seconds:02d}"


def _render_player(track: Track, audio_format: str) -> None:
    """Show an audio player for the track's stream.

    Args:
        track: Track to play.
        audio_format: Jamendo audio format code of the stream.
    """
    if is_jamendo_media_url(track.audio_url):
        st.audio(track.audio_url, format=audio_mime(audio_format))


def _render_send(client_id: str, track: Track, audio_format: str, key: str) -> None:
    """Offer to load a track into the Upload tab, or to open that tab once the track is there.

    Args:
        client_id: Jamendo client id.
        track: Track to send.
        audio_format: Jamendo audio format code of the track's stream.
        key: Unique suffix for the widget keys of this track.
    """
    if not is_jamendo_media_url(track.audio_url):
        return
    sent = _sent_track()
    if sent is not None and sent.track.id == track.id and sent.audio_format == audio_format:
        st.button(
            OPEN_UPLOAD_LABEL,
            key=f"open-upload-{key}",
            type="primary",
            help=OPEN_UPLOAD_HELP,
            on_click=_open_upload_tab,
        )
        return
    if st.button(SEND_LABEL, key=f"send-{key}", help=SEND_HELP):
        _send_to_upload(client_id, track, audio_format)


def _open_upload_tab() -> None:
    """Switch to the Upload tab; as a button callback it runs before the tabs are drawn."""
    st.session_state[TABS_KEY] = UPLOAD_TAB


def _send_to_upload(client_id: str, track: Track, audio_format: str) -> None:
    """Fetch a track and put it in the Upload tab in place of any uploaded file.

    Args:
        client_id: Jamendo client id.
        track: Track to fetch.
        audio_format: Jamendo audio format code of the track's stream.
    """
    try:
        with st.spinner("Fetching from Jamendo"):
            sent = download_track(client_id, track, audio_format)
    except JamendoError as error:
        st.error(str(error))
        return
    st.session_state[SENT_TRACK_KEY] = sent
    st.session_state[UPLOAD_GENERATION_KEY] = st.session_state.get(UPLOAD_GENERATION_KEY, 0) + 1
    st.session_state.pop(ANALYZED_KEY, None)
    st.rerun()


def _render_download(client_id: str, track: Track, audio_format: str, key: str) -> None:
    """Offer a file download when the artist allows it.

    Args:
        client_id: Jamendo client id.
        track: Track to download.
        audio_format: Jamendo audio format code of the download.
        key: Unique suffix for the widget key of this track.
    """
    if not track.can_download or not is_jamendo_media_url(track.download_url):
        st.caption("Download disabled by the artist")
        return
    url = track.download_url

    def _fetch() -> bytes:
        """Download the track when the button is pressed.

        Returns:
            The audio file contents.
        """
        return download_audio(client_id, url)

    st.download_button(
        "Download",
        data=_fetch,
        file_name=download_filename(track, audio_format),
        mime=audio_mime(audio_format),
        key=f"download-{key}",
        help="Save this track from Jamendo.",
    )


st.set_page_config(page_title="Music Genre Classification")
st.title("Music Genre Classification")

_model_picker()
# Tracking the open tab lets a Jamendo track open the Upload tab; switching tabs then reruns the
# app, so both tabs are always drawn to keep their inputs.
upload_tab, jamendo_tab = st.tabs((UPLOAD_TAB, JAMENDO_TAB), key=TABS_KEY, on_change="rerun")
with upload_tab:
    _render_upload()
with jamendo_tab:
    _render_jamendo()
