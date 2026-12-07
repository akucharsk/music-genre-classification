# Copyright (C) 2026 Bartłomiej Kózka
"""Tests for evaluation and the training command."""

from __future__ import annotations

from typing import TYPE_CHECKING

from music_genre_classification.classifiers.registry import model_path
from music_genre_classification.classifiers.svm import SvmClassifier
from music_genre_classification.dataset.loading import split_dataset
from music_genre_classification.training.evaluation import evaluate
from music_genre_classification.training.train import main, train
from tests.synthetic import synthetic_dataset, write_dataset

if TYPE_CHECKING:
    from pathlib import Path


def test_svm_separates_the_genres() -> None:
    """The SVM reaches high accuracy on well-separated genres."""
    split = split_dataset(synthetic_dataset())
    classifier = SvmClassifier()
    classifier.fit(split)

    assert evaluate(classifier, split.validation).accuracy > 0.9


def test_evaluate_reports_accuracy_and_confusion() -> None:
    """Evaluation has an accuracy, a per-genre report and a square confusion matrix."""
    split = split_dataset(synthetic_dataset())
    classifier = SvmClassifier()
    classifier.fit(split)

    result = evaluate(classifier, split.validation)

    assert 0.0 <= result.accuracy <= 1.0
    assert "precision" in result.report
    assert result.confusion.shape == (2, 2)
    assert result.confusion.sum() == len(split.validation.labels)


def test_train_saves_the_model(tmp_path: Path) -> None:
    """Training from a data file evaluates the model and writes it to the model directory."""
    data = tmp_path / "data.json"
    write_dataset(data, synthetic_dataset())

    result = train("svm", data, tmp_path / "models")

    assert result.accuracy > 0.9
    assert model_path("svm", tmp_path / "models").exists()


def test_main_trains_a_neural_network_with_epoch_override(tmp_path: Path) -> None:
    """The command line trains the chosen model and saves it."""
    data = tmp_path / "data.json"
    write_dataset(data, synthetic_dataset())
    models = tmp_path / "models"

    main([
        "--model",
        "transformer",
        "--data",
        str(data),
        "--model-dir",
        str(models),
        "--epochs",
        "1",
    ])

    assert model_path("transformer", models).exists()
