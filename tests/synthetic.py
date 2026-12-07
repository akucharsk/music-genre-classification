# Copyright (C) 2026 Bartłomiej Kózka
"""Synthetic audio and datasets shared by the tests."""

from __future__ import annotations

import wave
from typing import TYPE_CHECKING

import numpy as np

from music_genre_classification.dataset.loading import Dataset
from music_genre_classification.dataset.preprocessing import save_dataset
from music_genre_classification.dataset.schema import MfccData
from music_genre_classification.features.mfcc import SAMPLE_RATE, SAMPLES_PER_TRACK

if TYPE_CHECKING:
    from pathlib import Path

TRACKS_PER_GENRE = 10
SEGMENTS_PER_TRACK = 3
FRAMES = 16
COEFFICIENTS = 8


def synthetic_dataset() -> Dataset:
    """Build two genres that differ in the direction of a ramp over time.

    Returns:
        A small, easily separable dataset of 60 segments from 20 tracks.
    """
    rng = np.random.default_rng(0)
    labels = np.repeat([0, 1], TRACKS_PER_GENRE * SEGMENTS_PER_TRACK)
    tracks = np.repeat(np.arange(2 * TRACKS_PER_GENRE), SEGMENTS_PER_TRACK)
    ramp = np.linspace(-1.0, 1.0, FRAMES)[None, :, None] * (2.0 * labels[:, None, None] - 1.0) * 3
    noise = rng.normal(scale=1.0, size=(len(labels), FRAMES, COEFFICIENTS))
    return Dataset(genres=("a", "b"), features=ramp + noise, labels=labels, tracks=tracks)


def write_dataset(path: Path, dataset: Dataset) -> None:
    """Write a dataset the way the preprocessing step does.

    Args:
        path: Destination file.
        dataset: Dataset to write.
    """
    data = MfccData(
        genres=list(dataset.genres),
        labels=dataset.labels.tolist(),
        tracks=dataset.tracks.tolist(),
        mfcc=dataset.features.tolist(),
    )
    save_dataset(data, path)


def write_noise_wav(path: Path, samples: int = SAMPLES_PER_TRACK) -> None:
    """Write a mono WAV file of random noise, creating parent directories.

    Args:
        path: Destination file.
        samples: Length of the recording in samples at ``SAMPLE_RATE``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.random.default_rng(0).integers(-16000, 16000, samples, dtype=np.int16)
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(SAMPLE_RATE)
        file.writeframes(pcm.tobytes())
