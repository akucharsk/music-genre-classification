# Copyright (C) 2026 Bartłomiej Kózka
"""Format and location of the MFCC dataset file that preprocessing writes and training reads."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

DEFAULT_DATASET_PATH = Path("data/data.json")
# Genres of GTZAN in the alphabetical order the preprocessing step labels them in.
GTZAN_GENRES = (
    "blues",
    "classical",
    "country",
    "disco",
    "hiphop",
    "jazz",
    "metal",
    "pop",
    "reggae",
    "rock",
)


class DatasetError(Exception):
    """Raised when the dataset, or the audio directory it is built from, is missing or invalid."""


class MfccData(TypedDict):
    """Serializable dataset: genre names, plus per segment its label, source track and MFCCs.

    Attributes:
        genres: Genre names; a label is an index into this list.
        labels: Genre index of every segment.
        tracks: Index of the source track of every segment.
        mfcc: MFCC matrix (frames by coefficients) of every segment.
    """

    genres: list[str]
    labels: list[int]
    tracks: list[int]
    mfcc: list[list[list[float]]]
