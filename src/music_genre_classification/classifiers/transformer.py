# Copyright (C) 2026 Bartłomiej Kózka
"""Transformer encoder over the MFCC frames of a segment."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, ClassVar, override

import numpy as np
import torch
from torch import nn

from music_genre_classification.classifiers.torch_base import TorchClassifier, TrainingConfig

if TYPE_CHECKING:
    from numpy.typing import NDArray

_D_MODEL = 128
_NUM_HEADS = 4
_NUM_LAYERS = 4
_FEEDFORWARD_DIM = 256
_DROPOUT = 0.4
_HEAD_HIDDEN = 128
_MAX_LENGTH = 5000
_POSITION_BASE = 10000.0
_NOISE_STD = 0.005
_MAX_SHIFT = 5
_FREQUENCY_MASK_DIVISOR = 5
_TIME_MASK_DIVISOR = 10


class _PositionalEncoding(nn.Module):
    """Adds fixed sine and cosine position information to a sequence.

    Attributes:
        table: Precomputed encodings of shape (1, max_length, d_model).
    """

    table: torch.Tensor

    def __init__(self, d_model: int, max_length: int = _MAX_LENGTH) -> None:
        """Precompute the encoding table.

        Args:
            d_model: Size of the model's embeddings.
            max_length: Longest supported sequence.
        """
        super().__init__()
        position = torch.arange(max_length, dtype=torch.float32).unsqueeze(1)
        scale = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(_POSITION_BASE) / d_model)
        )
        table = torch.zeros(max_length, d_model)
        table[:, 0::2] = torch.sin(position * scale)
        table[:, 1::2] = torch.cos(position * scale)
        self.register_buffer("table", table.unsqueeze(0), persistent=False)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add the position encoding.

        Args:
            x: Tensor of shape (batch, length, d_model).

        Returns:
            Tensor of the same shape with positions added.
        """
        return x + self.table[:, : x.size(1), :]


class _TransformerNetwork(nn.Module):
    """Linear projection, positional encoding, encoder layers, mean pooling and a head."""

    def __init__(self, num_classes: int, feature_dim: int) -> None:
        """Build the layers.

        Args:
            num_classes: Number of genres to predict.
            feature_dim: Number of MFCC coefficients per frame.
        """
        super().__init__()
        # Layer names match the weights of the original project so they load unchanged.
        self.input_proj = nn.Linear(feature_dim, _D_MODEL)
        self.positional_encoding = _PositionalEncoding(_D_MODEL)
        layer = nn.TransformerEncoderLayer(
            d_model=_D_MODEL,
            nhead=_NUM_HEADS,
            dim_feedforward=_FEEDFORWARD_DIM,
            dropout=_DROPOUT,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=_NUM_LAYERS)
        self.classifier = nn.Sequential(
            nn.Linear(_D_MODEL, _HEAD_HIDDEN),
            nn.ReLU(),
            nn.Dropout(_DROPOUT),
            nn.Linear(_HEAD_HIDDEN, num_classes),
        )

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute class logits.

        Args:
            x: Tensor of shape (batch, frames, coefficients).

        Returns:
            Tensor of shape (batch, classes).
        """
        encoded = self.transformer(self.positional_encoding(self.input_proj(x)))
        logits: torch.Tensor = self.classifier(encoded.mean(dim=1))
        return logits


class TransformerClassifier(TorchClassifier):
    """Transformer genre classifier with noise, shift and masking augmentation.

    Attributes:
        name: Short identifier used on the command line and in file names.
        default_config: Hyper-parameters of the original experiments.
    """

    name: ClassVar[str] = "transformer"
    default_config: ClassVar[TrainingConfig] = TrainingConfig(
        epochs=150, learning_rate=5e-4, weight_decay=1e-3, lr_patience=5
    )

    @override
    def build_network(self, num_classes: int, feature_dim: int) -> nn.Module:
        """Create the untrained network.

        Args:
            num_classes: Number of genres.
            feature_dim: Number of MFCC coefficients per frame.

        Returns:
            The Transformer.
        """
        return _TransformerNetwork(num_classes, feature_dim)

    @override
    def prepare(self, features: NDArray[np.float64]) -> torch.Tensor:
        """Convert segments to a float tensor of shape (segments, frames, coefficients).

        Args:
            features: Array of shape (segments, frames, coefficients).

        Returns:
            The float tensor.
        """
        return torch.as_tensor(features, dtype=torch.float32)

    @override
    def augment(
        self, features: NDArray[np.float64], rng: np.random.Generator
    ) -> NDArray[np.float64]:
        """Add noise, roll in time and mask a random time-frequency block of every segment.

        Args:
            features: Array of shape (segments, frames, coefficients).
            rng: Random generator to draw from.

        Returns:
            Augmented copy of the segments.
        """
        return np.stack([_augment_segment(segment, rng) for segment in features])


def _augment_segment(segment: NDArray[np.float64], rng: np.random.Generator) -> NDArray[np.float64]:
    """Augment one MFCC matrix.

    Args:
        segment: Array of shape (frames, coefficients).
        rng: Random generator to draw from.

    Returns:
        Augmented copy of the matrix.
    """
    frames, coefficients = segment.shape
    noisy = segment + rng.normal(0.0, _NOISE_STD, segment.shape)
    shifted = np.roll(noisy, int(rng.integers(-_MAX_SHIFT, _MAX_SHIFT)), axis=0)
    frequency_width = int(rng.integers(0, max(coefficients // _FREQUENCY_MASK_DIVISOR, 1)))
    time_width = int(rng.integers(0, max(frames // _TIME_MASK_DIVISOR, 1)))
    frequency_start = int(rng.integers(0, coefficients - frequency_width + 1))
    time_start = int(rng.integers(0, frames - time_width + 1))
    shifted[
        time_start : time_start + time_width, frequency_start : frequency_start + frequency_width
    ] = 0
    return shifted
