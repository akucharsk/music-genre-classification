# Copyright (C) 2026 Antoni Kucharski
"""Tests for Jamendo audio formats and download file names."""

from __future__ import annotations

import pytest

from music_genre_classification.jamendo.audio import (
    TrackAudio,
    audio_mime,
    check_audio_format,
    download_filename,
)
from music_genre_classification.jamendo.errors import JamendoError
from tests.jamendo.samples import sample_track


def test_download_filename_and_mime() -> None:
    """File names drop unsafe characters and use the format extension."""
    track = sample_track(artist_name="AC/DC", name="Thunderstruck")

    assert download_filename(track, "mp32") == "AC_DC - Thunderstruck.mp3"
    assert download_filename(track, "flac") == "AC_DC - Thunderstruck.flac"
    assert audio_mime("ogg") == "audio/ogg"


def test_file_names_fall_back_to_the_id_or_a_default() -> None:
    """Without a usable artist and title the id, or else a fixed name, is used."""
    untitled = sample_track(artist_name=" ", name="...")

    assert download_filename(untitled, "ogg") == "1848357.ogg"
    assert download_filename(sample_track(track_id="", artist_name="", name=""), "ogg") == (
        "track.ogg"
    )


def test_unknown_formats_are_rejected() -> None:
    """Formats Jamendo does not serve raise a Jamendo error."""
    with pytest.raises(JamendoError, match="audio format"):
        audio_mime("wav")
    with pytest.raises(JamendoError, match="audio format"):
        download_filename(sample_track(), "wav")
    with pytest.raises(JamendoError, match="audio format"):
        check_audio_format("wav")


def test_track_audio_is_named_for_playback() -> None:
    """Fetched audio carries the file name and MIME type of its format."""
    audio = TrackAudio(sample_track(artist_name="AC/DC", name="Thunderstruck"), "ogg", b"audio")

    assert audio.file_name == "AC_DC - Thunderstruck.ogg"
    assert audio.mime == "audio/ogg"
