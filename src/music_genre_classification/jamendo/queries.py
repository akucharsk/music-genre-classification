# Copyright (C) 2026 Antoni Kucharski
"""What can be asked of Jamendo: searches, their filters and sort orders, and result windows.

Every part of a request knows the API parameters it stands for and checks its own values, so
invalid requests fail with a readable ``JamendoError`` before anything is sent.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal, get_args

from music_genre_classification.jamendo.audio import format_params, is_audio_format
from music_genre_classification.jamendo.errors import UNSUPPORTED_FORMAT, JamendoError

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import TypeAliasType

    from music_genre_classification.jamendo.audio import AudioFormat

type TagMode = Literal["all", "any"]
type VocalInstrumental = Literal["vocal", "instrumental"]
type AcousticElectric = Literal["acoustic", "electric"]
type Gender = Literal["male", "female"]
type Speed = Literal["verylow", "low", "medium", "high", "veryhigh"]
type TrackOrder = Literal[
    "relevance",
    "popularity_total",
    "listens_total",
    "downloads_total",
    "releasedate_desc",
    "duration_desc",
    "name",
]
type AlbumOrder = Literal[
    "popularity_total",
    "popularity_month",
    "popularity_week",
    "releasedate_desc",
    "name",
    "artist_name",
]
type TrackRelation = Literal["favorite", "like", "review"]
type TrackMark = Literal["favorite", "like"]

MAX_PAGE_SIZE = 200
MAX_DURATION_SECONDS = 7200
MAX_ARTIST_FILTER = 50
_MIN_PAGE_SIZE = 1
_DEFAULT_PAGE_SIZE = 10
_LANGUAGE_CODE_LENGTH = 2
_FEATURED_FLAG = "1"
_ID_SEPARATOR = " "  # Jamendo separates several ids or relations with spaces,
_TAG_SEPARATOR = "+"  # and several tags or speeds with plus signs.
_FORBIDDEN_TAG_CHARACTERS = frozenset("+ \t")  # would split one tag into several
# Album sort orders closest to track sort orders, for the album-based fallback search.
_FALLBACK_ALBUM_ORDERS: dict[TrackOrder, AlbumOrder] = {
    "releasedate_desc": "releasedate_desc",
    "name": "name",
}
_FALLBACK_ALBUM_ORDER: AlbumOrder = "popularity_total"

_UNSUPPORTED_ORDER = "Unsupported sort order."
_UNSUPPORTED_FILTER = "Unsupported search filter."
_UNSUPPORTED_ACTION = "Unsupported Jamendo action."
_INVALID_PAGE = "Page size or offset is invalid."
_INVALID_DURATION = "Duration range is invalid."
_INVALID_LANGUAGE = "Lyrics language must be a two-letter code."
_INVALID_ID = "Jamendo ids must be numbers."


def _values(alias: TypeAliasType) -> frozenset[str]:
    """Return the strings a ``Literal`` type alias allows.

    Args:
        alias: Type alias of a ``Literal`` of strings.

    Returns:
        The allowed strings.
    """
    return frozenset(get_args(alias.__value__))


_TAG_MODES = _values(TagMode)
_VOCALS = _values(VocalInstrumental)
_ACOUSTICS = _values(AcousticElectric)
_GENDERS = _values(Gender)
_SPEEDS = _values(Speed)
_TRACK_ORDERS = _values(TrackOrder)
_ALBUM_ORDERS = _values(AlbumOrder)
_TRACK_RELATIONS = _values(TrackRelation)
_TRACK_MARKS = _values(TrackMark)


@dataclass(frozen=True, slots=True)
class TextFilters:
    """Free-text, artist, language, and genre filters.

    Attributes:
        text: Free-text search over track, artist, album, and tag names.
        artist: Artist name to match.
        language: Two-letter lyrics language code, or None for any.
        tags: Genre tags to match.
        tag_mode: Whether a track must match all tags or any of them.
    """

    text: str = ""
    artist: str = ""
    language: str | None = None
    tags: tuple[str, ...] = ()
    tag_mode: TagMode = "all"

    @property
    def language_code(self) -> str | None:
        """The lyrics language in lowercase, or None when it is missing or blank."""
        code = (self.language or "").strip().lower()
        return code or None

    def problem(self) -> str | None:
        """Describe the first unsupported value of the filters.

        Returns:
            An error message, or None when the tag mode, the tags, and the language are valid.
        """
        code = self.language_code
        return _first_failure((
            (self.tag_mode in _TAG_MODES, _UNSUPPORTED_FILTER),
            (all(_tag_ok(tag) for tag in self.tags), _UNSUPPORTED_FILTER),
            (code is None or _language_ok(code), _INVALID_LANGUAGE),
        ))

    def to_params(self) -> dict[str, str]:
        """Build the API parameters of the set filters.

        Returns:
            Parameters for the tracks endpoint.
        """
        texts = _texts(search=self.text, artist_name=self.artist, lang=self.language_code)
        tag_key = "tags" if self.tag_mode == "all" else "fuzzytags"
        return texts | _joined(tag_key, self.tags)


@dataclass(frozen=True, slots=True)
class SoundFilters:
    """Timbre and performance filters.

    Attributes:
        vocal_instrumental: Restrict to vocal or instrumental tracks, or None for any.
        acoustic_electric: Restrict to acoustic or electric tracks, or None for any.
        gender: Restrict to male or female vocals, or None for any.
        speeds: Tempo classes to match; empty for any.
    """

    vocal_instrumental: VocalInstrumental | None = None
    acoustic_electric: AcousticElectric | None = None
    gender: Gender | None = None
    speeds: tuple[Speed, ...] = ()

    def problem(self) -> str | None:
        """Describe the first unsupported value of the filters.

        Returns:
            An error message, or None when every filter has a known value.
        """
        return _first_failure((
            (_unset_or_in(self.vocal_instrumental, _VOCALS), _UNSUPPORTED_FILTER),
            (_unset_or_in(self.acoustic_electric, _ACOUSTICS), _UNSUPPORTED_FILTER),
            (_unset_or_in(self.gender, _GENDERS), _UNSUPPORTED_FILTER),
            (_SPEEDS.issuperset(self.speeds), _UNSUPPORTED_FILTER),
        ))

    def to_params(self) -> dict[str, str]:
        """Build the API parameters of the set filters.

        Returns:
            Parameters for the tracks endpoint.
        """
        return _texts(
            vocalinstrumental=self.vocal_instrumental,
            acousticelectric=self.acoustic_electric,
            gender=self.gender,
        ) | _joined("speed", self.speeds)


@dataclass(frozen=True, slots=True)
class RangeFilters:
    """Featured flag and duration window, in seconds.

    Attributes:
        featured: Whether to return only featured tracks.
        duration_min: Minimum duration in seconds, or None for no lower bound.
        duration_max: Maximum duration in seconds, or None for no upper bound.
    """

    featured: bool = False
    duration_min: int | None = None
    duration_max: int | None = None

    def admits(self, duration: int) -> bool:
        """Check a track length against the duration window.

        Args:
            duration: Track length in seconds.

        Returns:
            True when the length is inside the window.
        """
        return (self.duration_min is None or duration >= self.duration_min) and (
            self.duration_max is None or duration <= self.duration_max
        )

    def problem(self) -> str | None:
        """Describe what is wrong with the duration window.

        Returns:
            An error message, or None when both bounds are in range and in order.
        """
        start, end = self._window()
        return None if 0 <= start <= end <= MAX_DURATION_SECONDS else _INVALID_DURATION

    def to_params(self) -> dict[str, str]:
        """Build the API parameters of the set filters.

        Returns:
            Parameters for the tracks endpoint.
        """
        params = {"featured": _FEATURED_FLAG} if self.featured else {}
        if self.duration_min is not None or self.duration_max is not None:
            start, end = self._window()
            params["durationbetween"] = f"{start}_{end}"
        return params

    def _window(self) -> tuple[int, int]:
        """Return the duration window with missing bounds replaced by the widest ones.

        Returns:
            The shortest and longest allowed duration in seconds.
        """
        start = 0 if self.duration_min is None else self.duration_min
        end = MAX_DURATION_SECONDS if self.duration_max is None else self.duration_max
        return start, end


@dataclass(frozen=True, slots=True)
class PageRequest:
    """Sort order, audio format, and result window.

    Attributes:
        order: Jamendo sort order; ignored by endpoints with an order of their own.
        audio_format: Audio format used for streaming and downloads.
        limit: Maximum number of tracks on the page.
        offset: Index of the first track on the page.
    """

    order: TrackOrder = "relevance"
    audio_format: AudioFormat = "mp32"
    limit: int = _DEFAULT_PAGE_SIZE
    offset: int = 0

    def problem(self) -> str | None:
        """Describe what is wrong with the result window or the audio format.

        The sort order is checked by the searches that use it.

        Returns:
            An error message, or None when the window and the format are valid.
        """
        return _first_failure((
            (_window_ok(self.limit, self.offset), _INVALID_PAGE),
            (is_audio_format(self.audio_format), UNSUPPORTED_FORMAT),
        ))

    def validate(self) -> None:
        """Check the result window and the audio format.

        Raises:
            JamendoError: If the window or the format is invalid.
        """
        problem = self.problem()
        if problem is not None:
            raise JamendoError(problem)

    def to_params(self) -> dict[str, str]:
        """Build the result window and audio format parameters.

        Returns:
            Parameters shared by every endpoint that returns tracks.
        """
        window = {"limit": str(self.limit), "offset": str(self.offset)}
        return window | format_params(self.audio_format)


@dataclass(frozen=True, slots=True)
class TrackQuery:
    """A paginated Jamendo track search.

    Attributes:
        text: Text, artist, language, and genre filters.
        sound: Timbre and performance filters.
        span: Featured flag and duration window.
        page: Sort order, audio format, and result window.
        artist_ids: Only return tracks by these Jamendo artist ids; empty for any artist.
    """

    text: TextFilters = field(default_factory=TextFilters)
    sound: SoundFilters = field(default_factory=SoundFilters)
    span: RangeFilters = field(default_factory=RangeFilters)
    page: PageRequest = field(default_factory=PageRequest)
    artist_ids: tuple[str, ...] = ()

    def page_at(self, offset: int) -> TrackQuery:
        """Return a copy of this query starting at another offset.

        Args:
            offset: Index of the first track of the new page.

        Returns:
            A query identical to this one except for the page offset.
        """
        return replace(self, page=replace(self.page, offset=offset))

    def validate(self) -> None:
        """Check that the query only uses supported values.

        Raises:
            JamendoError: If any part of the query is invalid.
        """
        problem = (
            self.page.problem()
            or _first_failure((
                (self.page.order in _TRACK_ORDERS, _UNSUPPORTED_ORDER),
                (_artist_ids_ok(self.artist_ids), _INVALID_ID),
            ))
            or self.text.problem()
            or self.sound.problem()
            or self.span.problem()
        )
        if problem is not None:
            raise JamendoError(problem)

    def to_params(self) -> dict[str, str]:
        """Build the search parameters for the tracks endpoint.

        Returns:
            The window, format, sort order, and set filters.
        """
        return (
            self.page.to_params()
            | {"order": self.page.order}
            | self.text.to_params()
            | self.sound.to_params()
            | self.span.to_params()
            | _ids("artist_id", self.artist_ids)
        )

    def album_fallbacks(self) -> tuple[AlbumQuery, ...]:
        """Translate this search into album searches, in the order to try them.

        Returns:
            A search by album name, followed by a search by artist name when the search text
            could also be an artist and no artist was given.
        """
        by_name = AlbumQuery(
            name=self.text.text,
            artist=self.text.artist,
            order=_FALLBACK_ALBUM_ORDERS.get(self.page.order, _FALLBACK_ALBUM_ORDER),
            limit=self.page.limit,
            offset=self.page.offset,
            artist_ids=self.artist_ids,
        )
        text = self.text.text.strip()
        if not text or self.text.artist.strip():
            return (by_name,)
        return by_name, replace(by_name, name="", artist=text)

    def album_skipped_filters(self) -> tuple[str, ...]:
        """Name the set filters that an album search cannot apply.

        Returns:
            The names of the filters, as the search form labels them.
        """
        checks = (
            ("Genres", bool(self.text.tags)),
            ("Lyrics language", self.text.language_code is not None),
            ("Vocals", self.sound.vocal_instrumental is not None),
            ("Acoustics", self.sound.acoustic_electric is not None),
            ("Singer", self.sound.gender is not None),
            ("Speed", bool(self.sound.speeds)),
            ("Featured tracks only", self.span.featured),
        )
        return tuple(name for name, is_set in checks if is_set)


@dataclass(frozen=True, slots=True)
class AlbumQuery:
    """A paginated Jamendo album search.

    Attributes:
        name: Text to look for in album names.
        artist: Artist name to match.
        order: Jamendo album sort order.
        limit: Maximum number of albums on the page.
        offset: Index of the first album on the page.
        artist_ids: Only return albums by these Jamendo artist ids; empty for any artist.
    """

    name: str = ""
    artist: str = ""
    order: AlbumOrder = "popularity_total"
    limit: int = _DEFAULT_PAGE_SIZE
    offset: int = 0
    artist_ids: tuple[str, ...] = ()

    def page_at(self, offset: int) -> AlbumQuery:
        """Return a copy of this query starting at another offset.

        Args:
            offset: Index of the first album of the new page.

        Returns:
            A query identical to this one except for the offset.
        """
        return replace(self, offset=offset)

    def validate(self) -> None:
        """Check that the query only uses supported values.

        Raises:
            JamendoError: If the window, the sort order, or an artist id is invalid.
        """
        problem = _first_failure((
            (_window_ok(self.limit, self.offset), _INVALID_PAGE),
            (self.order in _ALBUM_ORDERS, _UNSUPPORTED_ORDER),
            (_artist_ids_ok(self.artist_ids), _INVALID_ID),
        ))
        if problem is not None:
            raise JamendoError(problem)

    def to_params(self) -> dict[str, str]:
        """Build the search parameters for the albums endpoint.

        Returns:
            The window, sort order, and set filters.
        """
        window = {"limit": str(self.limit), "offset": str(self.offset), "order": self.order}
        names = _texts(namesearch=self.name, artist_name=self.artist)
        return window | names | _ids("artist_id", self.artist_ids)


def check_window(limit: int, offset: int = 0) -> None:
    """Require a page size Jamendo accepts and an offset that is not negative.

    Args:
        limit: Maximum number of results.
        offset: Index of the first result.

    Raises:
        JamendoError: If either is out of range.
    """
    if not _window_ok(limit, offset):
        raise JamendoError(_INVALID_PAGE)


def check_relations(relations: Iterable[str]) -> None:
    """Require marks a user can put on tracks.

    Args:
        relations: Marks to check.

    Raises:
        JamendoError: If a mark is not supported.
    """
    if not _TRACK_RELATIONS.issuperset(relations):
        raise JamendoError(_UNSUPPORTED_FILTER)


def check_mark(mark: str) -> None:
    """Require a mark that can be added to a track.

    Args:
        mark: Mark to check.

    Raises:
        JamendoError: If the mark cannot be added.
    """
    if mark not in _TRACK_MARKS:
        raise JamendoError(_UNSUPPORTED_ACTION)


def checked_id(value: str) -> str:
    """Require a numeric Jamendo id.

    Args:
        value: Raw id.

    Returns:
        The id without surrounding whitespace.

    Raises:
        JamendoError: If the id is not a number.
    """
    stripped = value.strip()
    if not _is_id(stripped):
        raise JamendoError(_INVALID_ID)
    return stripped


def joined_ids(ids: Iterable[str]) -> str:
    """Join ids or relations the way Jamendo expects several of them in one parameter.

    Args:
        ids: Values to join.

    Returns:
        The values separated by spaces.
    """
    return _ID_SEPARATOR.join(ids)


def _first_failure(checks: Iterable[tuple[bool, str]]) -> str | None:
    """Pick the message of the first check that did not pass.

    Args:
        checks: Pairs of a check result and the message to show when it failed.

    Returns:
        The message, or None when every check passed.
    """
    return next((message for passed, message in checks if not passed), None)


def _window_ok(limit: int, offset: int) -> bool:
    """Check a result window.

    Args:
        limit: Maximum number of results.
        offset: Index of the first result.

    Returns:
        True when Jamendo accepts the page size and the offset is not negative.
    """
    return _MIN_PAGE_SIZE <= limit <= MAX_PAGE_SIZE and offset >= 0


def _texts(**values: str | None) -> dict[str, str]:
    """Keep the parameters whose value has non-blank text.

    Args:
        **values: Parameter names and their raw values, None for unset.

    Returns:
        The parameters with surrounding whitespace removed.
    """
    stripped = {key: (value or "").strip() for key, value in values.items()}
    return {key: value for key, value in stripped.items() if value}


def _joined(key: str, values: Iterable[str]) -> dict[str, str]:
    """Build a parameter listing several cleaned values, joined with plus signs.

    Args:
        key: Parameter name.
        values: Values to lowercase and strip; blank ones are dropped.

    Returns:
        The parameter, or nothing when no value is left.
    """
    cleaned = [value.strip().lower() for value in values if value.strip()]
    return {key: _TAG_SEPARATOR.join(cleaned)} if cleaned else {}


def _ids(key: str, ids: tuple[str, ...]) -> dict[str, str]:
    """Build a parameter listing several ids.

    Args:
        key: Parameter name.
        ids: Ids to list.

    Returns:
        The parameter, or nothing when there are no ids.
    """
    return {key: joined_ids(ids)} if ids else {}


def _unset_or_in(value: str | None, allowed: frozenset[str]) -> bool:
    """Check that an optional value is one of the allowed ones.

    Args:
        value: Value to check, or None.
        allowed: Accepted values.

    Returns:
        True when the value is None or allowed.
    """
    return value is None or value in allowed


def _is_id(value: str) -> bool:
    """Check that a value is a Jamendo id.

    Args:
        value: Value to check.

    Returns:
        True when the value consists of ASCII digits only.
    """
    return value.isascii() and value.isdigit()


def _artist_ids_ok(artist_ids: tuple[str, ...]) -> bool:
    """Check the artist filter.

    Args:
        artist_ids: Artist ids to check.

    Returns:
        True when there are not too many ids and each one is a number.
    """
    return len(artist_ids) <= MAX_ARTIST_FILTER and all(_is_id(item) for item in artist_ids)


def _tag_ok(tag: str) -> bool:
    """Check that a tag is non-blank and has no separator characters.

    Args:
        tag: Tag to check.

    Returns:
        True when the tag is valid.
    """
    stripped = tag.strip()
    return bool(stripped) and _FORBIDDEN_TAG_CHARACTERS.isdisjoint(stripped)


def _language_ok(code: str) -> bool:
    """Check that a normalized language code is two ASCII letters.

    Args:
        code: Lowercase language code.

    Returns:
        True when the code is well formed.
    """
    return len(code) == _LANGUAGE_CODE_LENGTH and code.isascii() and code.isalpha()
