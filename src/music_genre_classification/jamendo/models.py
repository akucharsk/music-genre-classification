# Copyright (C) 2026 Antoni Kucharski
"""What the Jamendo API returns: tracks, albums, artists, playlists, users, and result pages."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Track:
    """A Jamendo track that can be played or downloaded.

    Attributes:
        id: Jamendo track id.
        name: Track title.
        artist_name: Name of the artist.
        album_name: Album title, empty when unknown.
        duration: Length in seconds.
        audio_url: Streaming URL.
        download_url: Download URL, empty when unavailable.
        download_allowed: Whether the artist allows downloading.
        image_url: Cover image URL, empty when unavailable.
        license_url: Creative Commons license URL, empty when unknown.
        genres: Genre tags of the track.
        artist_id: Jamendo artist id, empty when unknown.
        album_id: Jamendo album id, empty when unknown or for singles.
    """

    id: str
    name: str
    artist_name: str
    album_name: str
    duration: int
    audio_url: str
    download_url: str
    download_allowed: bool
    image_url: str
    license_url: str
    genres: tuple[str, ...] = ()
    artist_id: str = ""
    album_id: str = ""

    @property
    def can_download(self) -> bool:
        """Whether the artist allows this track to be downloaded.

        Returns:
            True when downloading is allowed and a download URL exists.
        """
        return self.download_allowed and bool(self.download_url)


@dataclass(frozen=True, slots=True)
class TrackPage:
    """One page of Jamendo search results.

    Attributes:
        tracks: Tracks on this page.
        total: Number of tracks matching the whole search; the number of matching albums when
            the page comes from albums.
        offset: Index of the first track on this page.
        limit: Maximum number of tracks per page.
        from_albums: Whether Jamendo's track search returned nothing and the tracks were taken
            from matching albums instead, one per album.
        skipped_filters: Names of the filters the album-based search could not apply.
    """

    tracks: tuple[Track, ...]
    total: int
    offset: int
    limit: int
    from_albums: bool = False
    skipped_filters: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Album:
    """A Jamendo album.

    Attributes:
        id: Jamendo album id.
        name: Album title.
        artist_name: Name of the artist, empty when unknown.
        artist_id: Jamendo artist id, empty when unknown.
        release_date: Release date as ``yyyy-mm-dd``, empty when unknown.
        image_url: Cover image URL, empty when unavailable.
    """

    id: str
    name: str
    artist_name: str = ""
    artist_id: str = ""
    release_date: str = ""
    image_url: str = ""


@dataclass(frozen=True, slots=True)
class AlbumPage:
    """One page of Jamendo album search results.

    Attributes:
        albums: Albums on this page.
        total: Number of albums matching the whole search.
        offset: Index of the first album on this page.
        limit: Maximum number of albums per page.
    """

    albums: tuple[Album, ...]
    total: int
    offset: int
    limit: int


@dataclass(frozen=True, slots=True)
class Artist:
    """A Jamendo artist.

    Attributes:
        id: Jamendo artist id.
        name: Artist name.
        image_url: Picture URL, empty when unavailable.
    """

    id: str
    name: str
    image_url: str = ""


@dataclass(frozen=True, slots=True)
class Playlist:
    """A Jamendo playlist.

    Attributes:
        id: Jamendo playlist id.
        name: Playlist name.
        user_name: Name of the user who made it, empty when unknown.
        creation_date: Creation date as ``yyyy-mm-dd``, empty when unknown.
    """

    id: str
    name: str
    user_name: str = ""
    creation_date: str = ""


@dataclass(frozen=True, slots=True)
class JamendoUser:
    """A Jamendo user account.

    Attributes:
        id: Jamendo user id.
        name: Login name.
        display_name: Name shown on Jamendo, empty when unset.
        image_url: Avatar URL, empty when unavailable.
    """

    id: str
    name: str
    display_name: str = ""
    image_url: str = ""

    @property
    def label(self) -> str:
        """The name to show for this user.

        Returns:
            The display name, or the login name when there is none.
        """
        return self.display_name or self.name
