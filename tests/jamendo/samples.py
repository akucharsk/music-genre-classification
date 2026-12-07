# Copyright (C) 2026 Antoni Kucharski
"""Sample Jamendo data shared by the Jamendo tests."""

from __future__ import annotations

from music_genre_classification.jamendo.models import Track

AUDIO_URL = "https://prod-1.storage.jamendo.com/?trackid=1848357&format=mp32"
DOWNLOAD_URL = "https://prod-1.storage.jamendo.com/download/track/1848357/mp32/"
IMAGE_URL = "https://usercontent.jamendo.com?type=album&id=368084"


def sample_track(
    *,
    track_id: str = "1848357",
    artist_name: str = "Artist",
    name: str = "Song",
    download_allowed: bool = True,
    download_url: str = DOWNLOAD_URL,
) -> Track:
    """Build a playable track.

    Args:
        track_id: Jamendo track id.
        artist_name: Name of the artist.
        name: Track title.
        download_allowed: Whether the artist allows downloading.
        download_url: Download URL, empty when unavailable.

    Returns:
        The track.
    """
    return Track(
        id=track_id,
        name=name,
        artist_name=artist_name,
        album_name="Album",
        duration=90,
        audio_url=AUDIO_URL,
        download_url=download_url,
        download_allowed=download_allowed,
        image_url=IMAGE_URL,
        license_url="https://creativecommons.org/licenses/by/4.0/",
        genres=("rock",),
    )
