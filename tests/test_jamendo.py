# Copyright (C) 2026 Antoni Kucharski
"""Tests for the Jamendo client."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Self, cast

import httpx
import pytest

from music_genre_classification.jamendo import (
    Album,
    AlbumQuery,
    Artist,
    JamendoClient,
    JamendoError,
    JamendoUser,
    PageRequest,
    Playlist,
    RangeFilters,
    SoundFilters,
    Speed,
    TextFilters,
    Track,
    TrackAudio,
    TrackPage,
    TrackQuery,
    audio_mime,
    configured_value,
    download_audio,
    download_filename,
    download_track,
    is_jamendo_media_url,
)

AUDIO_URL = "https://prod-1.storage.jamendo.com/?trackid=1848357&format=mp32"
DOWNLOAD_URL = "https://prod-1.storage.jamendo.com/download/track/1848357/mp32/"
IMAGE_URL = "https://usercontent.jamendo.com?type=album&id=368084"
Handler = Callable[[httpx.Request], httpx.Response]


def test_search_sends_filters_and_parses_tracks() -> None:
    """Filtered searches encode Jamendo parameters and keep usable tracks."""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=_payload([_track_json(), "skip", {"id": "2"}], total=41))

    page = _search(_filtered_query(), handler)

    params = dict(requests[0].url.params)
    assert params["search"] == "sunrise"
    assert params["artist_name"] == "fankel"
    assert params["lang"] == "en"
    assert params["tags"] == "rock+jazz"
    assert "fuzzytags" not in params
    assert params["vocalinstrumental"] == "instrumental"
    assert params["acousticelectric"] == "acoustic"
    assert params["gender"] == "female"
    assert params["speed"] == "high+veryhigh"
    assert params["featured"] == "1"
    assert params["durationbetween"] == "30_180"
    assert params["order"] == "popularity_total"
    assert params["audioformat"] == "ogg"
    assert params["audiodlformat"] == "ogg"
    assert params["limit"] == "20"
    assert params["offset"] == "20"
    assert params["fullcount"] == "true"
    assert params["type"] == "single albumtrack"
    assert str(requests[0].url).startswith("https://api.jamendo.com/v3.0/tracks/")
    assert page.total == 41
    assert page.offset == 20
    assert len(page.tracks) == 1
    track = page.tracks[0]
    assert track.name == "Manana"
    assert track.artist_name == "fankel"
    assert track.duration == 272
    assert track.genres == ("rock",)
    assert track.can_download
    assert track.audio_url == AUDIO_URL


def test_search_omits_empty_filters() -> None:
    """An empty query only sends the paging and format parameters."""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=_payload([], total=0))

    page = _search(TrackQuery(), handler)

    assert page.tracks == ()
    assert page.total == 0
    assert set(requests[0].url.params) == {
        "client_id",
        "format",
        "limit",
        "offset",
        "fullcount",
        "audioformat",
        "audiodlformat",
        "imagesize",
        "include",
        "order",
        "type",
    }


def test_match_any_uses_fuzzy_tags_and_open_duration() -> None:
    """Matching any genre uses fuzzy tags, and a minimum duration supplies the end."""
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(dict(request.url.params))
        return httpx.Response(200, json=_payload([], total="15"))

    query = TrackQuery(
        text=TextFilters(tags=("pop", "rock"), tag_mode="any"),
        span=RangeFilters(duration_min=30),
    )
    page = _search(query, handler)

    assert seen["fuzzytags"] == "pop+rock"
    assert "tags" not in seen
    assert seen["durationbetween"] == "30_7200"
    assert page.total == 15


def test_failed_status_uses_the_api_message() -> None:
    """A failed Jamendo status surfaces the API error message."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"headers": {"status": "failed", "error_message": "bad client"}, "results": []},
        )

    with pytest.raises(JamendoError, match="bad client"):
        _search(TrackQuery(), handler)


def test_http_and_json_errors_are_reported() -> None:
    """Transport failures and invalid documents become Jamendo errors."""

    def unavailable(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    def invalid(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not-json")

    with pytest.raises(JamendoError, match="Could not reach Jamendo"):
        _search(TrackQuery(), unavailable)
    with pytest.raises(JamendoError, match="invalid JSON"):
        _search(TrackQuery(), invalid)


def test_download_returns_audio_bytes() -> None:
    """Allowed Jamendo URLs are fetched as bytes."""
    content = b"ID3fake-audio"

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=content)

    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as http,
        JamendoClient("client-id", http=http) as client,
    ):
        assert client.download(DOWNLOAD_URL) == content


def test_download_rejects_untrusted_host() -> None:
    """Downloads never leave Jamendo hosts."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"nope")

    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as http,
        JamendoClient("client-id", http=http) as client,
        pytest.raises(JamendoError, match="not on Jamendo"),
    ):
        client.download("https://evil.test/track.mp3")


def test_owned_client_can_close() -> None:
    """A client that opens its own HTTP connection can close it."""
    client = JamendoClient("client-id")
    client.close()


def test_download_rejects_a_redirect_off_jamendo() -> None:
    """A Jamendo URL that redirects elsewhere is not returned."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "evil.test":
            return httpx.Response(200, content=b"stolen")
        return httpx.Response(302, headers={"location": "https://evil.test/track"})

    with (
        httpx.Client(
            transport=httpx.MockTransport(handler),
            follow_redirects=True,
        ) as http,
        JamendoClient("client-id", http=http) as client,
        pytest.raises(JamendoError, match="not on Jamendo"),
    ):
        client.download(DOWNLOAD_URL)


def test_missing_client_id_is_rejected() -> None:
    """A blank client id cannot open a client."""
    with pytest.raises(JamendoError, match="client id"):
        JamendoClient("  ")


@pytest.mark.parametrize(
    "query",
    [
        TrackQuery(page=PageRequest(limit=0)),
        TrackQuery(page=PageRequest(limit=201)),
        TrackQuery(page=PageRequest(offset=-1)),
        TrackQuery(page=PageRequest(order="nope")),
        TrackQuery(text=TextFilters(language="english")),
        TrackQuery(text=TextFilters(tags=("rock+pop",))),
        TrackQuery(span=RangeFilters(duration_min=20, duration_max=10)),
        TrackQuery(sound=SoundFilters(speeds=(cast("Speed", "nope"),))),
    ],
)
def test_invalid_queries_are_rejected(query: TrackQuery) -> None:
    """Out-of-range filters fail before a request is sent."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_payload([], total=0))

    with pytest.raises(JamendoError, match=r"invalid|Unsupported|language|Duration|filter"):
        _search(query, handler)


@pytest.mark.parametrize(
    ("url", "allowed"),
    [
        (AUDIO_URL, True),
        (DOWNLOAD_URL, True),
        (IMAGE_URL, True),
        ("https://api.jamendo.com/v3.0/tracks/", True),
        ("https://jamendo.com/track/1", True),
        ("http://prod-1.storage.jamendo.com/file", False),
        ("https://jamendo.com.evil.test/file", False),
        ("https://notjamendo.com/file", False),
        ("", False),
    ],
)
def test_is_jamendo_media_url(url: str, *, allowed: bool) -> None:
    """Only https URLs on Jamendo hosts are accepted."""
    assert is_jamendo_media_url(url) is allowed


def test_download_filename_and_mime() -> None:
    """File names drop unsafe characters and use the format extension."""
    track = _track(artist_name="AC/DC", name="Thunderstruck")
    assert download_filename(track, "mp32") == "AC_DC - Thunderstruck.mp3"
    assert download_filename(track, "flac") == "AC_DC - Thunderstruck.flac"
    assert audio_mime("ogg") == "audio/ogg"
    with pytest.raises(JamendoError, match="audio format"):
        audio_mime("wav")


def test_download_is_unavailable_without_permission() -> None:
    """A track cannot be downloaded when the artist or the URL disallows it."""
    denied = _track(download_allowed=False, download_url="")
    missing_url = _track(download_allowed=True, download_url="")
    assert not denied.can_download
    assert not missing_url.can_download


def test_configured_value_prefers_the_first_non_empty_string() -> None:
    """Environment and secrets values are trimmed, and blanks are skipped."""
    assert configured_value("  ", " secret ") == "secret"
    assert configured_value(None, 12, "") is None


def test_download_audio_uses_the_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """The download helper opens a client and fetches the given URL."""
    seen: dict[str, str] = {}

    class _Client:
        def __init__(self, client_id: str) -> None:
            """Remember the client id passed by the helper."""
            self.client_id = client_id
            seen["client_id"] = client_id

        def __enter__(self) -> Self:
            """Return this fake client."""
            return self

        def __exit__(self, *_exc: object) -> None:
            """Close the fake client."""

        def download(self, url: str) -> bytes:
            """Record the URL and return placeholder audio.

            Returns:
                Placeholder audio bytes.
            """
            seen["url"] = url
            return b"audio" if self.client_id else b""

    monkeypatch.setattr("music_genre_classification.jamendo.JamendoClient", _Client)
    assert download_audio("client-id", DOWNLOAD_URL) == b"audio"
    assert seen == {"client_id": "client-id", "url": DOWNLOAD_URL}


def test_download_track_fetches_the_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    """A track's stream is fetched, even when downloads are disallowed, and named for playback."""
    fetched: list[tuple[str, str]] = []

    def fake_download(client_id: str, url: str) -> bytes:
        fetched.append((client_id, url))
        return b"audio"

    monkeypatch.setattr("music_genre_classification.jamendo.download_audio", fake_download)
    track = _track(artist_name="AC/DC", name="Thunderstruck", download_allowed=False)

    audio = download_track("client-id", track, "ogg")

    assert fetched == [("client-id", AUDIO_URL)]
    assert audio == TrackAudio(track, "ogg", b"audio")
    assert audio.file_name == "AC_DC - Thunderstruck.ogg"
    assert audio.mime == "audio/ogg"


def test_download_track_rejects_unknown_formats_before_fetching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unsupported format fails without contacting Jamendo."""

    def fail_download(_client_id: str, _url: str) -> bytes:
        pytest.fail("The track should not be fetched.")

    monkeypatch.setattr("music_genre_classification.jamendo.download_audio", fail_download)
    with pytest.raises(JamendoError, match="audio format"):
        download_track("client-id", _track(), "wav")


def _search(query: TrackQuery, handler: Handler) -> TrackPage:
    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as http,
        JamendoClient("client-id", http=http) as client,
    ):
        return client.search_tracks(query)


def _filtered_query() -> TrackQuery:
    return TrackQuery(
        text=TextFilters(
            text=" sunrise ",
            artist=" fankel ",
            language=" EN ",
            tags=("Rock", "Jazz"),
            tag_mode="all",
        ),
        sound=SoundFilters(
            vocal_instrumental="instrumental",
            acoustic_electric="acoustic",
            gender="female",
            speeds=("high", "veryhigh"),
        ),
        span=RangeFilters(featured=True, duration_min=30, duration_max=180),
        page=PageRequest(order="popularity_total", audio_format="ogg", limit=20, offset=20),
    )


def _payload(tracks: list[object], *, total: int | str) -> dict[str, object]:
    return {
        "headers": {
            "status": "success",
            "code": 0,
            "error_message": "",
            "results_count": len(tracks),
            "results_fullcount": total,
        },
        "results": tracks,
    }


def _track_json(track_id: str = "1848357") -> dict[str, object]:
    return {
        "id": track_id,
        "name": "Manana",
        "duration": 272,
        "artist_name": "fankel",
        "album_name": "Manana",
        "audio": AUDIO_URL,
        "audiodownload": DOWNLOAD_URL,
        "audiodownload_allowed": True,
        "image": IMAGE_URL,
        "license_ccurl": "https://creativecommons.org/licenses/by-nc-nd/3.0/",
        "musicinfo": {"tags": {"genres": ["rock", "  ", 3]}},
    }


def _track(
    *,
    track_id: str = "1848357",
    artist_name: str = "Artist",
    name: str = "Song",
    download_allowed: bool = True,
    download_url: str = DOWNLOAD_URL,
) -> Track:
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


def test_similar_tracks_sends_the_track_id() -> None:
    """Similar tracks are requested by id with genre info, and parsed like search results."""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=_payload([_track_json()], total=1))

    page = _with_client(
        handler,
        lambda client: client.similar_tracks("42", PageRequest(audio_format="ogg", limit=5)),
    )

    params = dict(requests[0].url.params)
    assert requests[0].url.path == "/v3.0/tracks/similar/"
    assert params["id"] == "42"
    assert params["include"] == "musicinfo"
    assert params["limit"] == "5"
    assert params["audioformat"] == "ogg"
    assert [track.name for track in page.tracks] == ["Manana"]


def test_recommend_interleaves_similar_tracks_and_skips_known_ones() -> None:
    """Each seed contributes in turn; seeds, excluded ids, and repeats are left out."""
    similar = {"1": ["10", "11", "2"], "2": ["11", "20", "21"]}
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seed = request.url.params["id"]
        asked.append(seed)
        tracks: list[object] = [_track_json(track_id=item) for item in similar[seed]]
        return httpx.Response(200, json=_payload(tracks, total=len(tracks)))

    seeds = (_track(track_id="1"), _track(track_id="2"))
    picked = _with_client(
        handler,
        lambda client: client.recommend(seeds, PageRequest(limit=3), frozenset({"20"})),
    )

    assert asked == ["1", "2"]
    assert [track.id for track in picked] == ["10", "11", "21"]


def test_search_albums_sends_filters_and_parses_albums() -> None:
    """Album searches send the name and artist filters and keep usable albums."""
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(dict(request.url.params))
        albums = [_album_json(), {"id": "9"}, "skip"]
        return httpx.Response(200, json=_payload(albums, total=12))

    query = AlbumQuery(name=" night ", artist="fankel", order="releasedate_desc", limit=20)
    page = _with_client(handler, lambda client: client.search_albums(query))

    assert seen["namesearch"] == "night"
    assert seen["artist_name"] == "fankel"
    assert seen["order"] == "releasedate_desc"
    assert seen["limit"] == "20"
    assert page.total == 12
    assert page.albums == (
        Album(
            id="368084",
            name="Manana",
            artist_name="fankel",
            artist_id="7",
            release_date="2021-05-01",
            image_url=IMAGE_URL,
        ),
    )


def test_album_tracks_take_missing_details_from_the_album() -> None:
    """Album tracks get the artist, album name, and cover of their album."""
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(dict(request.url.params))
        track = {"id": "5", "name": "Intro", "duration": 61, "audio": AUDIO_URL, "image": ""}
        album = _album_json() | {"tracks": [track, {"id": "6"}]}
        return httpx.Response(200, json=_payload([album], total=1))

    tracks = _with_client(handler, lambda client: client.album_tracks("368084", "flac"))

    assert seen["id"] == "368084"
    assert seen["order"] == "track_position"
    assert seen["audioformat"] == "flac"
    assert len(tracks) == 1
    track = tracks[0]
    assert (track.artist_name, track.album_name, track.image_url) == ("fankel", "Manana", IMAGE_URL)
    assert (track.album_id, track.artist_id) == ("368084", "7")


def test_user_tracks_send_the_token_and_read_nested_tracks() -> None:
    """A user's marked tracks are read from inside the returned user object."""
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(dict(request.url.params))
        track = _track_json() | {"image": "", "album_image": IMAGE_URL}
        user = _user_json() | {"tracks": [track]}
        return httpx.Response(200, json=_payload([user], total=1))

    tracks = _with_client(
        handler,
        lambda client: client.user_tracks("token", ("favorite", "like"), PageRequest(limit=50)),
    )

    assert seen["access_token"] == "token"
    assert seen["relation"] == "favorite like"
    assert seen["track_type"] == "single albumtrack"
    assert seen["order"] == "updatedate_desc"
    assert seen["limit"] == "50"
    assert [track.image_url for track in tracks] == [IMAGE_URL]


def test_user_library_reads_artists_albums_and_profile() -> None:
    """Followed artists, saved albums, and the profile are parsed from user results."""

    def handler(request: httpx.Request) -> httpx.Response:
        nested: dict[str, dict[str, object]] = {
            "/v3.0/users/artists/": {"artists": [{"id": "7", "name": "fankel"}, {"name": "x"}]},
            "/v3.0/users/albums/": {"albums": [_album_json()]},
            "/v3.0/users/": {},
        }
        user = _user_json() | nested[request.url.path]
        return httpx.Response(200, json=_payload([user], total=1))

    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as http,
        JamendoClient("client-id", http=http) as client,
    ):
        artists = client.followed_artists("token")
        albums = client.saved_albums("token")
        user = client.current_user("token")

    assert artists == (Artist(id="7", name="fankel"),)
    assert [album.name for album in albums] == ["Manana"]
    assert user == JamendoUser(id="972174", name="listener", display_name="Listener")
    assert user.label == "Listener"


def test_current_user_requires_a_user_in_the_response() -> None:
    """An empty users response is an error rather than an anonymous user."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_payload([], total=0))

    with pytest.raises(JamendoError, match="logged-in user"):
        _with_client(handler, lambda client: client.current_user("token"))


def test_playlists_are_listed_by_user_and_opened_by_id() -> None:
    """Playlists are found by user id and their tracks come nested in the playlist."""
    seen: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(dict(request.url.params))
        if request.url.path == "/v3.0/playlists/":
            listing: dict[str, object] = {
                "id": "3",
                "name": "Mix",
                "user_name": "listener",
                "creationdate": "2024",
            }
            return httpx.Response(200, json=_payload([listing], total=1))
        playlist: dict[str, object] = {"id": "3", "name": "Mix", "tracks": [_track_json()]}
        return httpx.Response(200, json=_payload([playlist], total=1))

    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as http,
        JamendoClient("client-id", http=http) as client,
    ):
        playlists = client.user_playlists("972174")
        tracks = client.playlist_tracks("3", "mp32")

    assert seen[0]["user_id"] == "972174"
    assert seen[1]["id"] == "3"
    assert playlists == (Playlist(id="3", name="Mix", user_name="listener", creation_date="2024"),)
    assert [track.name for track in tracks] == ["Manana"]


def test_write_methods_post_the_token_and_ids() -> None:
    """Favorites, likes, follows, and saved albums are sent as form posts."""
    sent: list[tuple[str, str, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        form = dict(httpx.QueryParams(request.content.decode()))
        sent.append((request.method, request.url.path, form))
        return httpx.Response(200, json=_payload([], total=0))

    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as http,
        JamendoClient("client-id", http=http) as client,
    ):
        client.mark_track("token", "10", "favorite")
        client.mark_track("token", "10", "like")
        client.follow_artist("token", "7")
        client.save_album("token", "368084")

    assert [(method, path) for method, path, _form in sent] == [
        ("POST", "/v3.0/setuser/favorite/"),
        ("POST", "/v3.0/setuser/like/"),
        ("POST", "/v3.0/setuser/fan/"),
        ("POST", "/v3.0/setuser/myalbum/"),
    ]
    assert sent[0][2] == {
        "client_id": "client-id",
        "format": "json",
        "access_token": "token",
        "track_id": "10",
    }
    assert sent[2][2]["artist_id"] == "7"
    assert sent[3][2]["album_id"] == "368084"


def test_write_failures_and_bad_input_are_reported() -> None:
    """Jamendo's refusal is surfaced, and bad ids or tokens never reach the network."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"headers": {"status": "failed", "error_message": "read only plan"}},
        )

    with pytest.raises(JamendoError, match="read only plan"):
        _with_client(handler, lambda client: client.mark_track("token", "10", "like"))
    with pytest.raises(JamendoError, match="numbers"):
        _with_client(handler, lambda client: client.follow_artist("token", "7&x=1"))
    with pytest.raises(JamendoError, match="not logged in"):
        _with_client(handler, lambda client: client.save_album(" ", "1"))
    with pytest.raises(JamendoError, match="Unsupported"):
        _with_client(handler, lambda client: client.mark_track("token", "1", cast("Any", "x")))


def test_writes_refused_for_the_client_explain_the_api_plan() -> None:
    """Jamendo's "credential is not authorized" on a write points the owner at the API plan."""

    def handler(_request: httpx.Request) -> httpx.Response:
        body = {
            "headers": {
                "status": "failed",
                "code": 5,
                "error_message": "Jamendo Api Invalid Client Id Error: not authorized..",
            }
        }
        return httpx.Response(200, json=body)

    with pytest.raises(JamendoError, match="client id for write requests") as refused:
        _with_client(handler, lambda client: client.save_album("token", "368084"))
    assert "devportal.jamendo.com" in str(refused.value)


def test_posts_never_follow_redirects() -> None:
    """A redirect answer to a write is an error, so the token is not sent anywhere else."""
    hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        return httpx.Response(307, headers={"location": "https://evil.test/steal"})

    with (
        httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True) as http,
        JamendoClient("client-id", http=http) as client,
        pytest.raises(JamendoError),
    ):
        client.mark_track("token", "10", "favorite")
    assert hosts == ["api.jamendo.com"]


def test_http_errors_use_the_message_in_the_body() -> None:
    """When Jamendo explains an HTTP error in the body, that explanation is shown."""

    def handler(_request: httpx.Request) -> httpx.Response:
        body = {"headers": {"status": "failed", "error_message": "Your access token has expired"}}
        return httpx.Response(401, json=body)

    with pytest.raises(JamendoError, match="access token has expired"):
        _with_client(handler, lambda client: client.current_user("token"))


def test_artist_filter_is_sent_and_validated() -> None:
    """Followed-artist searches send the ids; non-numeric ids are rejected."""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=_payload([], total=0))

    _search(TrackQuery(artist_ids=("7", "8")), handler)
    assert requests[0].url.params["artist_id"] == "7 8"
    with pytest.raises(JamendoError, match="numbers"):
        _search(TrackQuery(artist_ids=("7+8",)), handler)


def test_album_queries_and_pages_are_validated() -> None:
    """Out-of-range album queries and library limits fail before a request is sent."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_payload([], total=0))

    with pytest.raises(JamendoError, match="Unsupported sort"):
        _with_client(handler, lambda client: client.search_albums(AlbumQuery(order="nope")))
    with pytest.raises(JamendoError, match="numbers"):
        _with_client(handler, lambda client: client.search_albums(AlbumQuery(artist_ids=("x",))))
    with pytest.raises(JamendoError, match="invalid"):
        _with_client(handler, lambda client: client.search_albums(AlbumQuery(limit=0)))
    with pytest.raises(JamendoError, match="invalid"):
        _with_client(handler, lambda client: client.followed_artists("token", limit=500))
    with pytest.raises(JamendoError, match="audio format"):
        _with_client(handler, lambda client: client.album_tracks("1", cast("Any", "wav")))
    with pytest.raises(JamendoError, match="filter"):
        _with_client(
            handler,
            lambda client: client.user_tracks("token", (cast("Any", "x"),), PageRequest()),
        )


def test_empty_track_search_falls_back_to_album_tracks() -> None:
    """When track search finds nothing at all, each matching album gives its first fitting track."""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/v3.0/albums/":
            albums: list[object] = [_album_json("1"), _album_json("2")]
            return httpx.Response(200, json=_payload(albums, total=30))
        if request.url.path == "/v3.0/albums/tracks/":
            listing: list[object] = [
                _album_json("2") | {"tracks": [_nested_track("21", 400), _nested_track("22", 100)]},
                _album_json("1") | {"tracks": [_nested_track("11", 90)]},
            ]
            return httpx.Response(200, json=_payload(listing, total=2))
        return httpx.Response(200, json=_payload([], total=0))

    query = TrackQuery(
        text=TextFilters(text="night", tags=("jazz",)),
        sound=SoundFilters(gender="female"),
        span=RangeFilters(duration_max=200),
        page=PageRequest(order="relevance", audio_format="ogg", limit=10, offset=10),
    )
    page = _search(query, handler)

    paths = [request.url.path for request in requests]
    assert paths == ["/v3.0/tracks/", "/v3.0/tracks/", "/v3.0/albums/", "/v3.0/albums/tracks/"]
    albums = requests[2].url.params
    assert (albums["namesearch"], albums["order"]) == ("night", "popularity_total")
    assert (albums["limit"], albums["offset"]) == ("10", "10")
    listing = requests[3].url.params
    assert (listing["id"], listing["limit"], listing["audioformat"]) == ("1 2", "2", "ogg")
    assert [track.id for track in page.tracks] == ["11", "22"]
    assert page.tracks[1].album_id == "2"
    assert (page.from_albums, page.total, page.offset) == (True, 30, 10)
    assert page.skipped_filters == ("Genres", "Singer")


def test_empty_search_stays_empty_while_track_search_works() -> None:
    """A search that matches nothing is not replaced when Jamendo's track search is healthy."""
    paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        probe = "fullcount" not in request.url.params
        tracks: list[object] = [_track_json()] if probe else []
        return httpx.Response(200, json=_payload(tracks, total=len(tracks)))

    page = _search(TrackQuery(text=TextFilters(tags=("jazz",))), handler)

    assert paths == ["/v3.0/tracks/", "/v3.0/tracks/"]
    assert (page.tracks, page.total, page.from_albums) == ((), 0, False)


def test_album_fallback_tries_the_text_as_an_artist_and_keeps_artist_filters() -> None:
    """Text matching no album is tried as an artist name; followed artists and sort carry over."""
    album_requests: list[httpx.QueryParams] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path != "/v3.0/albums/":
            return httpx.Response(200, json=_payload([], total=0))
        album_requests.append(request.url.params)
        found: list[object] = [] if "namesearch" in request.url.params else [_album_json()]
        return httpx.Response(200, json=_payload(found, total=len(found)))

    query = TrackQuery(
        text=TextFilters(text="Tryad"),
        page=PageRequest(order="releasedate_desc"),
        artist_ids=("7", "8"),
    )
    page = _search(query, handler)

    assert [params.get("namesearch") for params in album_requests] == ["Tryad", None]
    assert album_requests[1]["artist_name"] == "Tryad"
    assert {params["artist_id"] for params in album_requests} == {"7 8"}
    assert {params["order"] for params in album_requests} == {"releasedate_desc"}
    assert (page.from_albums, page.total, page.tracks, page.skipped_filters) == (True, 1, (), ())


def _with_client[T](handler: Handler, call: Callable[[JamendoClient], T]) -> T:
    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as http,
        JamendoClient("client-id", http=http) as client,
    ):
        return call(client)


def _album_json(album_id: str = "368084") -> dict[str, object]:
    return {
        "id": album_id,
        "name": "Manana",
        "artist_id": "7",
        "artist_name": "fankel",
        "releasedate": "2021-05-01",
        "image": IMAGE_URL,
    }


def _nested_track(track_id: str, duration: int) -> dict[str, object]:
    return {"id": track_id, "name": f"Track {track_id}", "duration": duration, "audio": AUDIO_URL}


def _user_json() -> dict[str, object]:
    return {"id": "972174", "name": "listener", "dispname": "Listener", "image": ""}
