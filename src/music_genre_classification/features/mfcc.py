# Copyright (C) 2026 Bartłomiej Kózka
"""Cut audio into fixed-length segments and describe each one with MFCC coefficients."""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import librosa

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    import numpy as np
    from numpy.typing import NDArray

SAMPLE_RATE = 22050
_TRACK_DURATION_SECONDS = 30  # every GTZAN track lasts 30 seconds
SAMPLES_PER_TRACK = SAMPLE_RATE * _TRACK_DURATION_SECONDS
_DECODE_ERROR = "Could not decode the audio."


class AudioError(Exception):
    """Raised when audio bytes or a file cannot be decoded."""


@dataclass(frozen=True, slots=True)
class MfccConfig:
    """Parameters of the MFCC extraction.

    Attributes:
        num_mfcc: Number of MFCC coefficients per frame.
        n_fft: Length of the FFT window.
        hop_length: Number of samples between consecutive frames.
        num_segments: Number of equal segments each track is split into.
    """

    num_mfcc: int = 13
    n_fft: int = 2048
    hop_length: int = 512
    num_segments: int = 10

    def __post_init__(self) -> None:
        """Validate that the configuration is usable.

        Raises:
            ValueError: If any parameter is not positive.
        """
        if min(self.num_mfcc, self.n_fft, self.hop_length, self.num_segments) < 1:
            msg = "All MFCC parameters must be positive."
            raise ValueError(msg)

    @property
    def samples_per_segment(self) -> int:
        """Number of audio samples in one segment."""
        return SAMPLES_PER_TRACK // self.num_segments

    @property
    def segment_seconds(self) -> float:
        """Duration of one segment in seconds."""
        return self.samples_per_segment / SAMPLE_RATE

    @property
    def frames_per_segment(self) -> int:
        """Number of MFCC frames a full-length segment produces."""
        return math.ceil(self.samples_per_segment / self.hop_length)


def load_signal(source: bytes | Path, *, max_seconds: float | None = None) -> NDArray[np.floating]:
    """Decode an audio file or in-memory recording into mono samples at ``SAMPLE_RATE``.

    Args:
        source: Audio file path or the raw bytes of an audio file (e.g. an upload or download).
        max_seconds: Only the first this many seconds are decoded; everything when omitted.

    Returns:
        The mono samples.

    Raises:
        AudioError: If the audio cannot be decoded.
    """
    target = io.BytesIO(source) if isinstance(source, bytes) else source
    try:
        signal, _ = librosa.load(target, sr=SAMPLE_RATE, duration=max_seconds)
    except Exception as error:  # librosa raises many unrelated types for undecodable input
        raise AudioError(_DECODE_ERROR) from error
    return signal


def split_segments(
    signal: NDArray[np.floating], config: MfccConfig
) -> Iterator[NDArray[np.floating]]:
    """Cut a track into ``config.num_segments`` equal segments, dropping an incomplete tail.

    Args:
        signal: Mono audio samples.
        config: Extraction parameters.

    Yields:
        Consecutive segments of exactly ``config.samples_per_segment`` samples.
    """
    size = config.samples_per_segment
    for index in range(config.num_segments):
        segment = signal[index * size : (index + 1) * size]
        if len(segment) == size:
            yield segment


def split_windows(
    signal: NDArray[np.floating], config: MfccConfig
) -> Iterator[NDArray[np.floating]]:
    """Cut a signal of any length into consecutive segment-sized windows.

    Args:
        signal: Mono audio samples.
        config: Extraction parameters.

    Yields:
        Windows of exactly ``config.samples_per_segment`` samples; an incomplete tail is dropped.
    """
    size = config.samples_per_segment
    for start in range(0, len(signal) - size + 1, size):
        yield signal[start : start + size]


def segment_mfcc(segment: NDArray[np.floating], config: MfccConfig) -> list[list[float]]:
    """Compute the MFCC matrix of one segment.

    Args:
        segment: Mono audio samples of one segment.
        config: Extraction parameters.

    Returns:
        Matrix of shape (frames, coefficients) as nested lists.
    """
    mfcc = librosa.feature.mfcc(
        y=segment,
        sr=SAMPLE_RATE,
        n_mfcc=config.num_mfcc,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
    )
    return mfcc.T.tolist()  # type: ignore[no-any-return]


def extract_audio_mfcc(
    source: bytes | Path, config: MfccConfig, *, max_seconds: float | None = None
) -> list[list[list[float]]]:
    """Extract MFCC matrices from one audio file or in-memory recording of any length.

    Uses the same segment size and MFCC parameters as dataset building, so the features match
    what a model was trained on. Audio that cannot be decoded raises ``AudioError``.

    Args:
        source: Audio file path or the raw bytes of an audio file (e.g. an upload or download).
        config: Extraction parameters.
        max_seconds: Only the first this many seconds are analyzed; the whole audio when omitted.

    Returns:
        One MFCC matrix per full segment; empty when the audio is shorter than one segment.
    """
    signal = load_signal(source, max_seconds=max_seconds)
    return [segment_mfcc(window, config) for window in split_windows(signal, config)]
