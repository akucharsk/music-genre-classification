# Copyright (C) 2026 Antoni Kucharski
"""Logged-in Jamendo users, and the server-side store that lets a browser return to its login."""

from __future__ import annotations

import hashlib
import secrets
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from music_genre_classification.jamendo.models import JamendoUser
    from music_genre_classification.jamendo.oauth import AccessToken

LOGIN_LIFETIME_SECONDS = 30 * 24 * 60 * 60
_LOGIN_ID_BYTES = 32
_LOGIN_ID_ALPHABET = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_")


@dataclass(frozen=True, slots=True)
class Account:
    """A logged-in Jamendo user.

    Attributes:
        user: The user's profile.
        token: The user's OAuth tokens.
    """

    user: JamendoUser
    token: AccessToken


@dataclass(frozen=True, slots=True)
class _Login:
    """An account kept in the store, and until when.

    Attributes:
        account: The logged-in user.
        expires_at: Unix time at which the login stops working.
    """

    account: Account
    expires_at: float


class LoginStore:
    """Logged-in accounts kept on the server, so a browser can return to its login.

    The browser only holds a random login id. Only a hash of each id is kept, so the
    store's contents cannot be turned back into a working id. Entries expire after
    ``LOGIN_LIFETIME_SECONDS``, and everything is lost when the server stops.
    """

    def __init__(self) -> None:
        """Create an empty store."""
        self._lock = threading.Lock()
        self._logins: dict[str, _Login] = {}

    def save(self, account: Account, now: float) -> str:
        """Keep an account under a new login id.

        Args:
            account: The logged-in user.
            now: Current Unix time.

        Returns:
            The login id to hand to the browser.
        """
        login_id = secrets.token_urlsafe(_LOGIN_ID_BYTES)
        with self._lock:
            self._logins = {
                key: login for key, login in self._logins.items() if login.expires_at > now
            }
            self._logins[_login_key(login_id)] = _Login(account, now + LOGIN_LIFETIME_SECONDS)
        return login_id

    def load(self, login_id: str, now: float) -> Account | None:
        """Return the account a login id belongs to.

        Args:
            login_id: Login id from the browser.
            now: Current Unix time.

        Returns:
            The account, or None when the id is unknown, expired, or malformed.
        """
        if not is_login_id(login_id):
            return None
        key = _login_key(login_id)
        with self._lock:
            login = self._logins.get(key)
            if login is None:
                return None
            if login.expires_at <= now:
                del self._logins[key]
                return None
            return login.account

    def update(self, login_id: str, account: Account) -> None:
        """Replace the account of an existing login, e.g. after its tokens were refreshed.

        Args:
            login_id: Login id the account is kept under.
            account: The account with its new tokens.
        """
        key = _login_key(login_id)
        with self._lock:
            login = self._logins.get(key)
            if login is not None:
                self._logins[key] = _Login(account, login.expires_at)

    def remove(self, login_id: str) -> None:
        """Forget a login, so its id no longer works.

        Args:
            login_id: Login id to forget.
        """
        with self._lock:
            self._logins.pop(_login_key(login_id), None)


def is_login_id(value: str) -> bool:
    """Check that a value has the shape of a login id made by ``LoginStore``.

    Args:
        value: Value to check, e.g. a cookie.

    Returns:
        True when the value could be a login id.
    """
    return 0 < len(value) <= 2 * _LOGIN_ID_BYTES and set(value) <= _LOGIN_ID_ALPHABET


def _login_key(login_id: str) -> str:
    """Return the key a login is stored under.

    Args:
        login_id: Login id from the browser.

    Returns:
        The hex SHA-256 of the id.
    """
    return hashlib.sha256(login_id.encode()).hexdigest()
