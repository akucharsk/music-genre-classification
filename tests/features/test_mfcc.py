# Copyright (C) 2026 Bartłomiej Kózka
"""Tests for MFCC extraction."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from music_genre_classification.features.mfcc import (
    SAMPLE_RATE,
    SAMPLES_PER_TRACK,
    AudioError,
    MfccConfig,
    extract_audio_mfcc,
    split_segments,
    split_windows,
)
from tests.synthetic import write_noise_wav

if TYPE_CHECKING:
    from pathlib import Path

CONFIG = MfccConfig(num_segments=3)


def test_config_derives_segment_sizes() -> None:
    """Segment length, duration and frame count follow from the configuration."""
    config = MfccConfig(num_segments=10, hop_length=512)

    assert config.samples_per_segment == SAMPLES_PER_TRACK // 10
    assert config.segment_seconds == config.samples_per_segment / SAMPLE_RATE
    assert config.frames_per_segment == 130


@pytest.mark.parametrize("field", ["num_mfcc", "n_fft", "hop_length", "num_segments"])
def test_config_rejects_non_positive_values(field: str) -> None:
    """Zero or negative parameters are refused."""
    with pytest.raises(ValueError, match="positive"):
        MfccConfig(**{field: 0})


def test_split_segments_drops_incomplete_tail() -> None:
    """A signal shorter than the full track yields only complete segments."""
    size = CONFIG.samples_per_segment
    signal = np.zeros(size * 2 + size // 2)

    segments = list(split_segments(signal, CONFIG))

    assert len(segments) == 2
    assert all(len(segment) == size for segment in segments)


def test_split_windows_covers_signals_of_any_length() -> None:
    """Every full window is returned, however long the signal is."""
    size = CONFIG.samples_per_segment
    signal = np.zeros(size * 5 + 10)

    assert len(list(split_windows(signal, CONFIG))) == 5
    assert list(split_windows(np.zeros(size - 1), CONFIG)) == []


def test_extract_audio_mfcc_accepts_bytes_and_paths(tmp_path: Path) -> None:
    """In-memory audio and files give identical features for the same recording."""
    path = tmp_path / "clip.wav"
    write_noise_wav(path, samples=SAMPLES_PER_TRACK * 2)

    from_path = extract_audio_mfcc(path, CONFIG)
    from_bytes = extract_audio_mfcc(path.read_bytes(), CONFIG)

    assert len(from_path) == 6
    assert len(from_path[0]) == CONFIG.frames_per_segment
    assert from_path == from_bytes


def test_extract_audio_mfcc_returns_nothing_for_short_audio(tmp_path: Path) -> None:
    """Audio shorter than one segment yields no segments."""
    path = tmp_path / "short.wav"
    write_noise_wav(path, samples=1000)

    assert extract_audio_mfcc(path, CONFIG) == []


def test_extract_audio_mfcc_rejects_undecodable_audio() -> None:
    """Bytes that are not audio raise AudioError."""
    with pytest.raises(AudioError, match="decode"):
        extract_audio_mfcc(b"not audio", CONFIG)
