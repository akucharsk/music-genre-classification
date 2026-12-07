# Copyright (C) 2026 Bartłomiej Kózka
"""Registry of the available genre classifiers and where their trained models are stored."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from music_genre_classification.classifiers.cnn import CnnClassifier
from music_genre_classification.classifiers.svm import SvmClassifier
from music_genre_classification.classifiers.transformer import TransformerClassifier

if TYPE_CHECKING:
    from music_genre_classification.classifiers.base import GenreClassifier

CLASSIFIERS: dict[str, type[GenreClassifier]] = {
    classifier.name: classifier
    for classifier in (SvmClassifier, CnnClassifier, TransformerClassifier)
}
DEFAULT_MODEL_DIR = Path("models")


def model_path(name: str, directory: Path = DEFAULT_MODEL_DIR) -> Path:
    """Return where a trained model of the given kind is stored.

    Args:
        name: Classifier name, one of ``CLASSIFIERS``.
        directory: Directory holding trained models.

    Returns:
        Path of the model file.
    """
    return directory / f"{name}{CLASSIFIERS[name].file_suffix}"


def available_models(directory: Path = DEFAULT_MODEL_DIR) -> list[str]:
    """List the classifiers that have a trained model file.

    Args:
        directory: Directory holding trained models.

    Returns:
        Names of the classifiers whose model file exists, in registry order.
    """
    return [name for name in CLASSIFIERS if model_path(name, directory).is_file()]
