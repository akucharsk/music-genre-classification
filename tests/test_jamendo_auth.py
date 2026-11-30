# Copyright (C) 2026 Antoni Kucharski
"""Tests for the Jamendo OAuth2 login."""

from __future__ import annotations

from collections.abc import Callable
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from music_genre_classification.jamendo import JamendoError, JamendoUser
from music_genre_classification.jamendo_auth import (
    LOGIN_LIFETIME_SECONDS,
    STATE_MAX_AGE_SECONDS,
    AccessToken,
    Account,
    JamendoOAuth,
    LoginStore,
    OAuthSettings,
    authorize_url,
    is_login_id,
    new_state,
    state_is_valid,
)

SECRET = "app-secret"
NOW = 1_700_000_000.0
SETTINGS = OAuthSettings("client-id", SECRET)
Handler = Callable[[httpx.Request], httpx.Response]


def test_authorize_url_asks_for_the_music_scope() -> None:
    """The login link carries the client id, scope, state, and optional redirect."""
    plain = _query(authorize_url(SETTINGS, "the-state"))
    redirected = _query(
        authorize_url(OAuthSettings("client-id", SECRET, "https://app.test/"), "the-state")
    )

    assert authorize_url(SETTINGS, "s").startswith("https://api.jamendo.com/v3.0/oauth/authorize?")
    assert plain == {
        "client_id": "client-id",
        "response_type": "code",
        "scope": "music",
        "state": "the-state",
    }
    assert redirected["redirect_uri"] == "https://app.test/"


def test_state_round_trips_and_rejects_tampering() -> None:
    """A fresh state validates; edits, other secrets, old states, and junk do not."""
    state = new_state(SECRET, NOW)
    issued, nonce, signature = state.split(".")

    assert state_is_valid(SECRET, state, NOW + 5)
    assert new_state(SECRET, NOW) != state
    assert not state_is_valid("other-secret", state, NOW)
    assert not state_is_valid(SECRET, f"{int(issued) + 1}.{nonce}.{signature}", NOW)
    assert not state_is_valid(SECRET, state, NOW + STATE_MAX_AGE_SECONDS + 1)
    assert not state_is_valid(SECRET, state, NOW - 10)
    assert not state_is_valid(SECRET, "garbage", NOW)
    assert not state_is_valid(SECRET, "", NOW)


def test_exchange_code_posts_the_grant_and_reads_tokens() -> None:
    """The code is traded for tokens with the client secret, without following redirects."""
    sent: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(dict(httpx.QueryParams(request.content.decode())))
        return httpx.Response(200, json=_token_json(expires_in="3600"))

    settings = OAuthSettings("client-id", SECRET, "https://app.test/")
    token = _with_oauth(handler, lambda oauth: oauth.exchange_code(" the-code ", NOW), settings)

    assert sent == [
        {
            "client_id": "client-id",
            "client_secret": SECRET,
            "grant_type": "authorization_code",
            "code": "the-code",
            "redirect_uri": "https://app.test/",
        },
    ]
    assert token == AccessToken("access", "refresh", NOW + 3600, "music")
    assert "access" not in repr(token)
    assert SECRET not in repr(settings)


def test_refresh_replaces_the_tokens() -> None:
    """Refreshing sends the refresh token and keeps it when Jamendo sends no new one."""
    sent: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(dict(httpx.QueryParams(request.content.decode())))
        return httpx.Response(200, json={"access_token": "new-access"})

    old = AccessToken("old-access", "old-refresh", NOW, "music")
    token = _with_oauth(handler, lambda oauth: oauth.refresh(old, NOW))

    assert sent[0]["grant_type"] == "refresh_token"
    assert sent[0]["refresh_token"] == "old-refresh"
    assert token.access_token == "new-access"
    assert token.refresh_token == "old-refresh"
    assert token.expires_at == NOW + 7200


def test_refused_grants_explain_why() -> None:
    """Jamendo's error description, or a generic message, becomes a Jamendo error."""

    def refused(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": "invalid_grant", "error_description": "expired"})

    def tokenless(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"headers": {"error_message": "bad client"}})

    def broken(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, content=b"<html>")

    with pytest.raises(JamendoError, match=r"login failed\. expired"):
        _with_oauth(refused, lambda oauth: oauth.exchange_code("code", NOW))
    with pytest.raises(JamendoError, match="bad client"):
        _with_oauth(tokenless, lambda oauth: oauth.exchange_code("code", NOW))
    with pytest.raises(JamendoError, match=r"^Jamendo login failed\.$"):
        _with_oauth(broken, lambda oauth: oauth.exchange_code("code", NOW))


def test_grants_never_follow_redirects() -> None:
    """A redirect from the token endpoint does not resend the client secret elsewhere."""
    hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        return httpx.Response(307, headers={"location": "https://evil.test/steal"})

    with pytest.raises(JamendoError):
        _with_oauth(handler, lambda oauth: oauth.exchange_code("code", NOW))
    assert hosts == ["api.jamendo.com"]


def test_bad_input_is_rejected_before_any_request() -> None:
    """Blank secrets, codes, refresh tokens, and foreign endpoints fail early."""

    def handler(_request: httpx.Request) -> httpx.Response:
        pytest.fail("no request expected")

    with pytest.raises(JamendoError, match="secret"):
        JamendoOAuth(OAuthSettings("client-id", " "))
    with pytest.raises(JamendoError, match="authorization code"):
        _with_oauth(handler, lambda oauth: oauth.exchange_code(" ", NOW))
    with pytest.raises(JamendoError, match="login failed"):
        _with_oauth(handler, lambda oauth: oauth.refresh(AccessToken("a", "", NOW), NOW))
    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as http,
        JamendoOAuth(SETTINGS, http=http, grant_url="https://evil.test/grant") as oauth,
        pytest.raises(JamendoError, match="not on Jamendo"),
    ):
        oauth.exchange_code("code", NOW)


def test_tokens_are_refreshed_a_minute_before_they_expire() -> None:
    """A token counts as needing a refresh during its last minute."""
    token = AccessToken("a", "r", expires_at=NOW + 3600)

    assert not token.needs_refresh(NOW)
    assert token.needs_refresh(NOW + 3541)


def test_owned_client_can_close() -> None:
    """A client that opens its own HTTP connection can close it."""
    JamendoOAuth(SETTINGS).close()


def test_login_store_returns_accounts_until_they_expire() -> None:
    """A saved login is found by its id until its lifetime ends, and only by that id."""
    store = LoginStore()
    account = _account("first")
    login_id = store.save(account, NOW)

    assert is_login_id(login_id)
    assert store.load(login_id, NOW + 1) == account
    assert store.load(login_id + "x", NOW + 1) is None
    assert store.load("not a login id!", NOW + 1) is None
    assert store.load(login_id, NOW + LOGIN_LIFETIME_SECONDS) is None
    assert store.load(login_id, NOW + 1) is None


def test_login_store_updates_and_removes_logins() -> None:
    """Refreshed tokens replace the stored ones; removed or expired logins stop working."""
    store = LoginStore()
    kept = store.save(_account("old"), NOW)
    stale = store.save(_account("stale"), NOW - LOGIN_LIFETIME_SECONDS)

    store.update(kept, _account("new"))
    store.update("unknown", _account("ignored"))
    later = store.save(_account("later"), NOW)

    assert store.load(stale, NOW) is None
    loaded = store.load(kept, NOW)
    assert loaded is not None
    assert loaded.token.access_token == "new"
    store.remove(kept)
    assert store.load(kept, NOW) is None
    assert store.load(later, NOW) is not None


def _account(access_token: str) -> Account:
    return Account(
        user=JamendoUser(id="1", name="listener"),
        token=AccessToken(access_token, "refresh", NOW + 3600),
    )


def _with_oauth[T](
    handler: Handler,
    call: Callable[[JamendoOAuth], T],
    settings: OAuthSettings = SETTINGS,
) -> T:
    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as http,
        JamendoOAuth(settings, http=http) as oauth,
    ):
        return call(oauth)


def _query(url: str) -> dict[str, str]:
    return {key: values[0] for key, values in parse_qs(urlsplit(url).query).items()}


def _token_json(*, expires_in: object) -> dict[str, object]:
    return {
        "access_token": "access",
        "refresh_token": "refresh",
        "expires_in": expires_in,
        "scope": "music",
        "token_type": "bearer",
    }
