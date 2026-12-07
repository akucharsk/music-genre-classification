# Copyright (C) 2026 Bartłomiej Kózka
"""Tests for building the MFCC dataset from GTZAN audio."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from music_genre_classification.dataset.preprocessing import (
    build_dataset,
    find_genres,
    save_dataset,
)
from music_genre_classification.dataset.schema import DatasetError, MfccData
from music_genre_classification.features.mfcc import MfccConfig
from tests.synthetic import write_noise_wav

if TYPE_CHECKING:
    from pathlib import Path

CONFIG = MfccConfig(num_segments=3)


def test_find_genres_is_sorted(tmp_path: Path) -> None:
    """Genre directories are returned alphabetically, files are ignored."""
    for name in ("rock", "blues", "jazz"):
        (tmp_path / name).mkdir()
    (tmp_path / "notes.txt").write_text("ignored")

    assert [path.name for path in find_genres(tmp_path)] == ["blues", "jazz", "rock"]


def test_find_genres_requires_existing_directory(tmp_path: Path) -> None:
    """A missing audio directory raises DatasetError."""
    with pytest.raises(DatasetError, match="not found"):
        find_genres(tmp_path / "missing")


def test_find_genres_requires_genres(tmp_path: Path) -> None:
    """An empty audio directory raises DatasetError."""
    with pytest.raises(DatasetError, match="No genre"):
        find_genres(tmp_path)


def test_build_dataset_labels_segments_and_skips_corrupt_tracks(tmp_path: Path) -> None:
    """Every segment is labeled by genre index and unreadable files are skipped."""
    write_noise_wav(tmp_path / "blues" / "blues.00000.wav")
    write_noise_wav(tmp_path / "jazz" / "jazz.00000.wav")
    (tmp_path / "jazz" / "jazz.00001.wav").write_bytes(b"not audio")

    data = build_dataset(tmp_path, CONFIG)

    assert data["genres"] == ["blues", "jazz"]
    assert data["labels"] == [0, 0, 0, 1, 1, 1]
    assert data["tracks"] == [0, 0, 0, 1, 1, 1]
    assert len(data["mfcc"]) == 6
    assert len(data["mfcc"][0]) == CONFIG.frames_per_segment
    assert len(data["mfcc"][0][0]) == CONFIG.num_mfcc


def test_save_dataset_round_trips(tmp_path: Path) -> None:
    """The JSON file contains the dataset and parent directories are created."""
    output = tmp_path / "nested" / "data.json"
    data = MfccData(genres=["blues"], labels=[0], tracks=[0], mfcc=[[[1.0, 2.0]]])

    save_dataset(data, output)

    assert json.loads(output.read_text(encoding="utf-8")) == data
