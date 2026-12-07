# Copyright (C) 2026 Antoni Kucharski
"""Jamendo audio formats, file names for downloaded tracks, and fetched track audio."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, NamedTuple

from music_genre_classification.jamendo.errors import UNSUPPORTED_FORMAT, JamendoError

if TYPE_CHECKING:
    from music_genre_classification.jamendo.models import Track

type AudioFormat = Literal["mp31", "mp32", "ogg", "flac"]

_MAX_FILENAME_STEM = 80
_FILENAME_FALLBACK = "track"
_UNSAFE_FILENAME_CHARACTERS = frozenset('<>:"/\\|?*')


class _FileType(NamedTuple):
    """How a file in one audio format is named and served.

    Attributes:
        extension: File name extension, without the dot.
        mime: MIME type.
    """

    extension: str
    mime: str


_FILE_TYPES: dict[str, _FileType] = {
    "mp31": _FileType("mp3", "audio/mpeg"),
    "mp32": _FileType("mp3", "audio/mpeg"),
    "ogg": _FileType("ogg", "audio/ogg"),
    "flac": _FileType("flac", "audio/flac"),
}


@dataclass(frozen=True, slots=True)
class TrackAudio:
    """The audio of a Jamendo track, fetched so it can be played and analyzed locally.

    Attributes:
        track: Track the audio belongs to.
        audio_format: Jamendo audio format code of the data.
        data: Raw bytes of the audio file.
    """

    track: Track
    audio_format: str
    data: bytes

    @property
    def file_name(self) -> str:
        """Safe file name made of the artist and title.

        Returns:
            The file name with the format's extension.
        """
        return download_filename(self.track, self.audio_format)

    @property
    def mime(self) -> str:
        """MIME type of the audio data.

        Returns:
            The MIME type of the audio format.
        """
        return audio_mime(self.audio_format)


def is_audio_format(audio_format: str) -> bool:
    """Check that Jamendo can stream and serve downloads in an audio format.

    Args:
        audio_format: Jamendo audio format code.

    Returns:
        True when the format is supported.
    """
    return audio_format in _FILE_TYPES


def check_audio_format(audio_format: str) -> None:
    """Require an audio format Jamendo can stream and serve downloads in.

    Args:
        audio_format: Jamendo audio format code.

    Raises:
        JamendoError: If the format is not supported.
    """
    if not is_audio_format(audio_format):
        raise JamendoError(UNSUPPORTED_FORMAT)


def format_params(audio_format: str) -> dict[str, str]:
    """Build the parameters that make Jamendo stream and serve downloads in a format.

    Args:
        audio_format: Jamendo audio format code.

    Returns:
        The streaming and download format parameters.
    """
    return {"audioformat": audio_format, "audiodlformat": audio_format}


def audio_mime(audio_format: str) -> str:
    """Return the MIME type of a Jamendo audio format.

    An unsupported format raises ``JamendoError``.

    Args:
        audio_format: Jamendo audio format code.

    Returns:
        The MIME type of the format.
    """
    check_audio_format(audio_format)
    return _FILE_TYPES[audio_format].mime


def download_filename(track: Track, audio_format: str) -> str:
    """Return a safe file name for a downloaded track.

    An unsupported format raises ``JamendoError``.

    Args:
        track: Track being downloaded.
        audio_format: Jamendo audio format code.

    Returns:
        File name made of the artist and title with the format's extension.
    """
    check_audio_format(audio_format)
    return f"{_filename_stem(track)}.{_FILE_TYPES[audio_format].extension}"


def _filename_stem(track: Track) -> str:
    """Build the file name without extension for a track.

    Args:
        track: Track being downloaded.

    Returns:
        A sanitized artist and title, falling back to the id or a default name.
    """
    artist_and_title = " - ".join(part for part in (track.artist_name, track.name) if part.strip())
    return (
        _sanitize_filename(artist_and_title) or _sanitize_filename(track.id) or _FILENAME_FALLBACK
    )


def _sanitize_filename(value: str) -> str:
    """Replace unsafe characters and shorten a file name.

    Args:
        value: Raw file name stem.

    Returns:
        A name that is safe to use on common file systems.
    """
    cleaned = "".join(
        character
        if character.isprintable() and character not in _UNSAFE_FILENAME_CHARACTERS
        else "_"
        for character in value
    )
    return " ".join(cleaned.split()).strip(" .")[:_MAX_FILENAME_STEM].strip(" .")
