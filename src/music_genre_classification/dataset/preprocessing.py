# Copyright (C) 2026 Bartłomiej Kózka
"""Extract MFCC features from the GTZAN audio files into the dataset file.

Run with ``python -m music_genre_classification.dataset.preprocessing``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from music_genre_classification.dataset.schema import DEFAULT_DATASET_PATH, DatasetError, MfccData
from music_genre_classification.features.mfcc import (
    AudioError,
    MfccConfig,
    load_signal,
    segment_mfcc,
    split_segments,
)

_LOGGER = logging.getLogger(__name__)

_DEFAULT_AUDIO_DIR = Path("data/genres_original")
_AUDIO_PATTERN = "*.wav"


def find_genres(audio_dir: Path) -> list[Path]:
    """List genre directories in alphabetical order.

    Args:
        audio_dir: Directory containing one sub-directory of audio files per genre.

    Returns:
        Sorted genre directories.

    Raises:
        DatasetError: If the directory does not exist or has no genre sub-directories.
    """
    if not audio_dir.is_dir():
        msg = f"Dataset directory not found: {audio_dir}"
        raise DatasetError(msg)
    genres = sorted(path for path in audio_dir.iterdir() if path.is_dir())
    if not genres:
        msg = f"No genre directories in: {audio_dir}"
        raise DatasetError(msg)
    return genres


def build_dataset(audio_dir: Path, config: MfccConfig) -> MfccData:
    """Build the MFCC dataset for all genres found in a directory.

    Tracks that cannot be decoded (GTZAN contains a known corrupt file) are skipped and logged.

    Args:
        audio_dir: Directory containing one sub-directory of audio files per genre.
        config: Extraction parameters.

    Returns:
        Genre names, per-segment labels, per-segment track indices and MFCC matrices.
    """
    data = MfccData(genres=[], labels=[], tracks=[], mfcc=[])
    track_id = 0
    for label, genre_dir in enumerate(find_genres(audio_dir)):
        data["genres"].append(genre_dir.name)
        _LOGGER.info("Processing genre: %s", genre_dir.name)
        for track in sorted(genre_dir.glob(_AUDIO_PATTERN)):
            try:
                matrices = _track_mfcc(track, config)
            except AudioError:
                _LOGGER.warning("Skipping unreadable track: %s", track, exc_info=True)
                continue
            data["mfcc"].extend(matrices)
            data["labels"].extend([label] * len(matrices))
            data["tracks"].extend([track_id] * len(matrices))
            track_id += 1
    return data


def save_dataset(data: MfccData, output_path: Path) -> None:
    """Write the dataset as JSON, creating parent directories when needed.

    Args:
        data: Dataset to serialize.
        output_path: Destination file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(data, file)


def main() -> None:
    """Extract MFCC features from the default audio directory into the default dataset file."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    data = build_dataset(_DEFAULT_AUDIO_DIR, MfccConfig())
    save_dataset(data, DEFAULT_DATASET_PATH)
    _LOGGER.info("Saved %d segments to %s", len(data["labels"]), DEFAULT_DATASET_PATH)


def _track_mfcc(path: Path, config: MfccConfig) -> list[list[list[float]]]:
    """Extract MFCC matrices for every full segment of one track.

    Args:
        path: Audio file to load.
        config: Extraction parameters.

    Returns:
        One MFCC matrix per segment with the expected number of frames.
    """
    segments = split_segments(load_signal(path), config)
    matrices = (segment_mfcc(segment, config) for segment in segments)
    return [matrix for matrix in matrices if len(matrix) == config.frames_per_segment]


if __name__ == "__main__":
    main()
