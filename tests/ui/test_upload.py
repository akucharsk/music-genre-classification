# Copyright (C) 2026 Antoni Kucharski
"""App tests of the Upload tab and the analysis of an uploaded file."""

from __future__ import annotations

import pytest

from music_genre_classification.classifiers import registry
from tests.ui.apptest import app, clickable
from tests.ui.fakes import wav_bytes

pytestmark = pytest.mark.usefixtures("_no_jamendo_login")


def test_app_runs_without_errors() -> None:
    """The app script executes without raising."""
    at = app().run()

    assert not at.exception
    assert at.title[0].value == "Music Genre Classification"
    assert len(at.file_uploader) == 1


def test_app_accepts_an_audio_file() -> None:
    """Uploading an audio file shows the file name."""
    at = app().run()
    at.file_uploader[0].set_value(("clip.wav", b"RIFF", "audio/wav"))
    at.run()

    assert not at.exception
    assert at.caption[0].value == "clip.wav"


@pytest.mark.usefixtures("fake_model")
def test_analyze_classifies_an_uploaded_file() -> None:
    """Analyzing a valid upload shows the predicted genre and the segment count."""
    at = app().run()
    at.file_uploader[0].set_value(("clip.wav", wav_bytes(seconds=7), "audio/wav"))
    at.run()
    clickable(at.button, "Analyze").click().run()

    assert not at.exception
    assert not at.error
    assert at.metric[0].label == "Predicted genre"
    assert at.metric[0].value == "Jazz"
    assert any("2 segments" in item.value for item in at.caption)


@pytest.mark.usefixtures("fake_model")
def test_heatmap_offers_time_steps_that_fit_the_track() -> None:
    """A 40 s track gets time steps up to 30 s, starting with one column per segment."""
    at = app().run()
    at.file_uploader[0].set_value(("clip.wav", wav_bytes(seconds=40), "audio/wav"))
    at.run()
    clickable(at.button, "Analyze").click().run()

    steps = next(box for box in at.selectbox if box.label == "Time step")

    assert not at.exception
    assert steps.options == ["Every segment", "10 s", "30 s"]
    assert steps.index == 0


@pytest.mark.usefixtures("fake_model")
def test_analyze_reports_undecodable_uploads() -> None:
    """Analyzing a broken upload shows an error instead of crashing."""
    at = app().run()
    at.file_uploader[0].set_value(("clip.wav", b"RIFF", "audio/wav"))
    at.run()
    clickable(at.button, "Analyze").click().run()

    assert not at.exception
    assert at.error[0].value == "Could not read this audio file."


def test_analyze_warns_when_no_model_is_trained(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without trained models the app explains how to get one."""
    monkeypatch.setattr(registry, "available_models", lambda *_args: [])
    at = app().run()
    at.file_uploader[0].set_value(("clip.wav", wav_bytes(seconds=7), "audio/wav"))
    at.run()
    clickable(at.button, "Analyze").click().run()

    assert not at.exception
    assert any("make train-svm" in item.value for item in at.sidebar.warning)
    assert any("make train-svm" in item.value for item in at.warning)
