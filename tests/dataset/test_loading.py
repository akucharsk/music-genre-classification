# Copyright (C) 2026 Bartłomiej Kózka
"""Tests for loading and splitting the dataset."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from music_genre_classification.dataset.loading import load_dataset, split_dataset
from music_genre_classification.dataset.schema import DatasetError
from tests.synthetic import synthetic_dataset, write_dataset

if TYPE_CHECKING:
    from pathlib import Path


def test_load_dataset_round_trips(tmp_path: Path) -> None:
    """A written dataset is loaded back with the same shapes."""
    path = tmp_path / "data.json"
    original = synthetic_dataset()
    write_dataset(path, original)

    loaded = load_dataset(path)

    assert loaded.genres == ("a", "b")
    assert loaded.features.shape == original.features.shape
    assert np.array_equal(loaded.labels, original.labels)


@pytest.mark.parametrize("content", ["not json", "[]", '{"genres": []}'])
def test_load_dataset_rejects_malformed_files(tmp_path: Path, content: str) -> None:
    """Invalid or incomplete JSON raises DatasetError."""
    path = tmp_path / "data.json"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(DatasetError):
        load_dataset(path)


def test_load_dataset_rejects_missing_file(tmp_path: Path) -> None:
    """A missing file raises DatasetError."""
    with pytest.raises(DatasetError, match="Could not read"):
        load_dataset(tmp_path / "missing.json")


def test_split_keeps_tracks_apart() -> None:
    """No track appears in both train and validation."""
    dataset = synthetic_dataset()
    split = split_dataset(dataset)

    assert not set(split.train.tracks) & set(split.validation.tracks)
    assert len(split.train.labels) + len(split.validation.labels) == len(dataset.labels)
