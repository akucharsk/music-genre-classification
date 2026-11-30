# Copyright (C) 2026 Antoni Kucharski
"""Streamlit genre analysis of an audio file with the model picked in the sidebar."""

from __future__ import annotations

from typing import TYPE_CHECKING

import streamlit as st

from music_genre_classification.classifiers.registry import CLASSIFIERS, model_path
from music_genre_classification.data_preprocessing import (
    AudioError,
    MfccConfig,
    extract_audio_mfcc,
)
from music_genre_classification.prediction import predict_track
from music_genre_classification.results import mfcc_image, render_prediction

if TYPE_CHECKING:
    from music_genre_classification.classifiers.base import GenreClassifier

_SECONDS_PER_MINUTE = 60
_MFCC_CONFIG = MfccConfig()
ANALYZE_LABEL = "Analyze"
_DECODE_ERROR = "Could not read this audio file."
_TOO_SHORT = "The audio is shorter than one segment, nothing to analyze."
MODEL_KEY = "model"
_MAX_ANALYSIS_SECONDS = 300
NO_MODELS = (
    "No trained models found in `models/`. Train one with `make train-svm`, `make train-cnn` or "
    "`make train-transformer`, or copy existing weights with `make import-weights`."
)
_MODEL_ERROR = "Could not load the selected model."
_FEATURE_CACHE_SIZE = 8


@st.cache_resource
def _load_classifier(name: str) -> GenreClassifier:
    """Load a trained classifier once and keep it between reruns.

    Args:
        name: Classifier name, one of the registered classifiers.

    Returns:
        The trained classifier.
    """
    return CLASSIFIERS[name].load(model_path(name))


@st.cache_data(max_entries=_FEATURE_CACHE_SIZE, show_spinner=False)
def _segments(audio: bytes) -> list[list[list[float]]]:
    """Extract MFCC segments once per recording, so reruns do not decode it again.

    Args:
        audio: Raw bytes of an audio file.

    Returns:
        One MFCC matrix (frames by coefficients) per segment of the first minutes.
    """
    return extract_audio_mfcc(audio, _MFCC_CONFIG, max_seconds=_MAX_ANALYSIS_SECONDS)


def render_analysis(audio: bytes, key: str, tags: tuple[str, ...] = ()) -> None:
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
            st.error(_DECODE_ERROR)
            return
        if not segments:
            st.warning(_TOO_SHORT)
            return
        try:
            prediction = predict_track(_load_classifier(name), segments)
        except (OSError, RuntimeError, KeyError, ValueError):
            st.error(_MODEL_ERROR)
            return
    st.caption(
        f"{len(segments)} segments of {prediction.segment_seconds:.0f} s classified by the "
        f"{name} model (first {_MAX_ANALYSIS_SECONDS // _SECONDS_PER_MINUTE} minutes at most)."
    )
    render_prediction(prediction, tags, key)
    with st.expander("MFCC features"):
        st.image(mfcc_image(segments), width="stretch", caption="MFCC over time")
