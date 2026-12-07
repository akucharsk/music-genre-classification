# Copyright (C) 2026 Antoni Kucharski
"""Tests for the server-side store of Jamendo logins."""

from __future__ import annotations

from music_genre_classification.jamendo.accounts import (
    LOGIN_LIFETIME_SECONDS,
    Account,
    LoginStore,
    is_login_id,
)
from music_genre_classification.jamendo.models import JamendoUser
from music_genre_classification.jamendo.oauth import AccessToken

NOW = 1_700_000_000.0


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
