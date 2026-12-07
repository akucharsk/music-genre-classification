# Copyright (C) 2026 Antoni Kucharski
"""Turn the items of Jamendo results into tracks, albums, artists, playlists, and users.

Jamendo's documents are loosely typed: numbers may come as text, and fields may be missing or
blank. An item without a required field is skipped instead of failing the whole response, and
URLs that do not point to Jamendo are dropped.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from music_genre_classification.jamendo.json_readers import (
    read_flag,
    read_int,
    read_list,
    read_object,
    read_text,
)
from music_genre_classification.jamendo.models import Album, Artist, JamendoUser, Playlist, Track
from music_genre_classification.jamendo.urls import is_jamendo_url

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

# Album tracks leave out what they share with their album; these fill it in (track key: album key).
_ALBUM_TRACK_DEFAULTS = {
    "artist_name": "artist_name",
    "artist_id": "artist_id",
    "album_name": "name",
    "album_id": "id",
    "image": "image",
}


def parse_all[T](items: Iterable[object], parse: Callable[[object], T | None]) -> tuple[T, ...]:
    """Parse result items, skipping the ones that are not usable.

    Args:
        items: Raw result items.
        parse: Parser returning None for unusable items.

    Returns:
        The usable parsed items.
    """
    return tuple(parsed for parsed in map(parse, items) if parsed is not None)


def nested_items(results: Iterable[object], key: str) -> list[object]:
    """Collect the items every result lists under a key.

    Endpoints such as ``users/tracks`` return the user with their tracks nested inside.

    Args:
        results: Raw result items.
        key: Name of the nested array, e.g. ``tracks``.

    Returns:
        The nested items of all results, in order.
    """
    items: list[object] = []
    for result in results:
        raw = read_object(result) or {}
        items.extend(read_list(raw.get(key)) or [])
    return items


def parse_track(item: object, defaults: Mapping[str, object] | None = None) -> Track | None:
    """Parse one track item.

    Args:
        item: Raw track item.
        defaults: Values to use for fields the item leaves blank, e.g. from its album.

    Returns:
        The track, or None when its id, title, artist, or stream is missing.
    """
    raw = read_object(item)
    if raw is None:
        return None
    for key, value in (defaults or {}).items():
        if read_text(raw.get(key)) is None:
            raw[key] = value
    track_id = read_text(raw.get("id"))
    name = read_text(raw.get("name"))
    artist_name = read_text(raw.get("artist_name"))
    audio_url = _jamendo_url(raw.get("audio"))
    if track_id is None or name is None or artist_name is None or not audio_url:
        return None
    return Track(
        id=track_id,
        name=name,
        artist_name=artist_name,
        album_name=_text(raw.get("album_name")),
        duration=read_int(raw.get("duration")) or 0,
        audio_url=audio_url,
        download_url=_jamendo_url(raw.get("audiodownload")),
        download_allowed=read_flag(raw.get("audiodownload_allowed")),
        image_url=_jamendo_url(raw.get("image")) or _jamendo_url(raw.get("album_image")),
        license_url=_text(raw.get("license_ccurl")),
        genres=_genres(raw),
        artist_id=_text(raw.get("artist_id")),
        album_id=_text(raw.get("album_id")),
    )


def parse_album_tracks(results: Iterable[object]) -> tuple[Track, ...]:
    """Parse the tracks nested in album results, filling in what they share with the album.

    Args:
        results: Raw album items with nested tracks.

    Returns:
        The usable tracks of all albums.
    """
    tracks: list[Track] = []
    for result in results:
        album = read_object(result) or {}
        defaults = {key: album.get(source) for key, source in _ALBUM_TRACK_DEFAULTS.items()}
        items = read_list(album.get("tracks")) or []
        tracks.extend(parse_all(items, partial(parse_track, defaults=defaults)))
    return tuple(tracks)


def parse_album(item: object) -> Album | None:
    """Parse one album item.

    Args:
        item: Raw album item.

    Returns:
        The album, or None when its id or name is missing.
    """
    found = _id_and_name(item)
    if found is None:
        return None
    raw, album_id, name = found
    return Album(
        id=album_id,
        name=name,
        artist_name=_text(raw.get("artist_name")),
        artist_id=_text(raw.get("artist_id")),
        release_date=_text(raw.get("releasedate")),
        image_url=_jamendo_url(raw.get("image")),
    )


def parse_artist(item: object) -> Artist | None:
    """Parse one artist item.

    Args:
        item: Raw artist item.

    Returns:
        The artist, or None when its id or name is missing.
    """
    found = _id_and_name(item)
    if found is None:
        return None
    raw, artist_id, name = found
    return Artist(id=artist_id, name=name, image_url=_jamendo_url(raw.get("image")))


def parse_playlist(item: object) -> Playlist | None:
    """Parse one playlist item.

    Args:
        item: Raw playlist item.

    Returns:
        The playlist, or None when its id or name is missing.
    """
    found = _id_and_name(item)
    if found is None:
        return None
    raw, playlist_id, name = found
    return Playlist(
        id=playlist_id,
        name=name,
        user_name=_text(raw.get("user_name")),
        creation_date=_text(raw.get("creationdate")),
    )


def parse_user(item: object) -> JamendoUser | None:
    """Parse one user item.

    Args:
        item: Raw user item.

    Returns:
        The user, or None when their id or name is missing.
    """
    found = _id_and_name(item)
    if found is None:
        return None
    raw, user_id, name = found
    return JamendoUser(
        id=user_id,
        name=name,
        display_name=_text(raw.get("dispname")),
        image_url=_jamendo_url(raw.get("image")),
    )


def _id_and_name(item: object) -> tuple[dict[str, object], str, str] | None:
    """Read the object, id, and name every catalog item has.

    Args:
        item: Raw result item.

    Returns:
        The object, its id, and its name, or None when any of them is missing.
    """
    raw = read_object(item)
    if raw is None:
        return None
    item_id = read_text(raw.get("id"))
    name = read_text(raw.get("name"))
    if item_id is None or name is None:
        return None
    return raw, item_id, name


def _genres(raw: Mapping[str, object]) -> tuple[str, ...]:
    """Read the genre tags of a track item.

    Args:
        raw: Raw track item.

    Returns:
        The non-blank genre names.
    """
    info = read_object(raw.get("musicinfo")) or {}
    tags = read_object(info.get("tags")) or {}
    genres = read_list(tags.get("genres")) or []
    return tuple(genre.strip() for genre in genres if isinstance(genre, str) and genre.strip())


def _jamendo_url(value: object) -> str:
    """Read a URL that must be on Jamendo.

    Args:
        value: Raw value.

    Returns:
        The URL, or an empty string when it is missing or not on Jamendo.
    """
    url = read_text(value)
    return url if url is not None and is_jamendo_url(url) else ""


def _text(value: object) -> str:
    """Read optional text.

    Args:
        value: Raw value.

    Returns:
        The text, or an empty string when it is missing.
    """
    return read_text(value) or ""
