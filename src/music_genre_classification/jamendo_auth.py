# Copyright (C) 2026 Antoni Kucharski
"""Jamendo OAuth2 login: authorization link, signed state, and token exchange.

Jamendo implements the OAuth2 authorization code grant with a single ``music`` scope, which
lets the app read and change the user's favorites, likes, followed artists, and albums. Access
tokens last two hours and come with a refresh token.

A Streamlit session does not survive the redirect to Jamendo and back, so the ``state``
parameter cannot be kept in session state. Instead it carries its creation time and an HMAC
made with the client secret, which proves that this app issued it recently.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Self
from urllib.parse import urlencode

import httpx

from music_genre_classification.jamendo import (
    API_ROOT,
    REQUEST_TIMEOUT_SECONDS,
    UNEXPECTED_HOST,
    UNREACHABLE,
    JamendoError,
    JamendoUser,
    is_jamendo_media_url,
)
from music_genre_classification.jamendo_json import read_int, read_object, read_text

if TYPE_CHECKING:
    from collections.abc import Mapping

_AUTHORIZE_URL = f"{API_ROOT}/oauth/authorize"
_GRANT_URL = f"{API_ROOT}/oauth/grant"
_SCOPE = "music"
_RESPONSE_TYPE = "code"
_AUTHORIZATION_GRANT = "authorization_code"
_REFRESH_GRANT = "refresh_token"
STATE_MAX_AGE_SECONDS = 600
_STATE_NONCE_BYTES = 16
_STATE_SEPARATOR = "."
_STATE_PARTS = 3
_STATE_CONTEXT = b"music-genre-classification/jamendo-oauth-state"
_REFRESH_MARGIN_SECONDS = 60
_DEFAULT_TOKEN_LIFETIME_SECONDS = 7200
LOGIN_LIFETIME_SECONDS = 30 * 24 * 60 * 60
_LOGIN_ID_BYTES = 32
_LOGIN_ID_ALPHABET = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_")

_LOGIN_FAILED = "Jamendo login failed."
_NO_CLIENT_CREDENTIALS = "Jamendo client secret is missing."
_MISSING_CODE = "Jamendo did not send an authorization code."


@dataclass(frozen=True, slots=True)
class OAuthSettings:
    """Credentials of the Jamendo application.

    Attributes:
        client_id: Jamendo client id.
        client_secret: Jamendo client secret; it never leaves the server.
        redirect_uri: Where Jamendo sends the user back, or None for the URL registered in the
            Jamendo developer portal.
    """

    client_id: str
    client_secret: str = field(repr=False)
    redirect_uri: str | None = None


@dataclass(frozen=True, slots=True)
class AccessToken:
    """OAuth tokens of a logged-in user.

    Attributes:
        access_token: Token sent with requests on the user's behalf.
        refresh_token: Token that obtains a new access token, empty when Jamendo sent none.
        expires_at: Unix time at which the access token stops working.
        scope: Scopes the user granted.
    """

    access_token: str = field(repr=False)
    refresh_token: str = field(repr=False)
    expires_at: float
    scope: str = ""

    def needs_refresh(self, now: float) -> bool:
        """Whether the access token has expired or is about to.

        Args:
            now: Current Unix time.

        Returns:
            True when less than a minute of validity is left.
        """
        return now >= self.expires_at - _REFRESH_MARGIN_SECONDS


@dataclass(frozen=True, slots=True)
class Account:
    """A logged-in Jamendo user.

    Attributes:
        user: The user's profile.
        token: The user's OAuth tokens.
    """

    user: JamendoUser
    token: AccessToken


class LoginStore:
    """Logged-in accounts kept on the server, so a browser can return to its login.

    The browser only holds a random login id. Only a hash of each id is kept, so the
    store's contents cannot be turned back into a working id. Entries expire after
    ``LOGIN_LIFETIME_SECONDS``, and everything is lost when the server stops.
    """

    def __init__(self) -> None:
        """Create an empty store."""
        self._lock = threading.Lock()
        self._entries: dict[str, tuple[Account, float]] = {}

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
            self._entries = {key: entry for key, entry in self._entries.items() if entry[1] > now}
            self._entries[_login_key(login_id)] = (account, now + LOGIN_LIFETIME_SECONDS)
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
            entry = self._entries.get(key)
            if entry is None:
                return None
            account, expires_at = entry
            if expires_at <= now:
                del self._entries[key]
                return None
            return account

    def update(self, login_id: str, account: Account) -> None:
        """Replace the account of an existing login, e.g. after its tokens were refreshed.

        Args:
            login_id: Login id the account is kept under.
            account: The account with its new tokens.
        """
        key = _login_key(login_id)
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._entries[key] = (account, entry[1])

    def remove(self, login_id: str) -> None:
        """Forget a login, so its id no longer works.

        Args:
            login_id: Login id to forget.
        """
        with self._lock:
            self._entries.pop(_login_key(login_id), None)


def is_login_id(value: str) -> bool:
    """Check that a value has the shape of a login id made by ``LoginStore``.

    Args:
        value: Value to check, e.g. a cookie.

    Returns:
        True when the value could be a login id.
    """
    return 0 < len(value) <= 2 * _LOGIN_ID_BYTES and set(value) <= _LOGIN_ID_ALPHABET


def authorize_url(settings: OAuthSettings, state: str) -> str:
    """Build the Jamendo page where the user approves the app.

    Args:
        settings: Credentials of the Jamendo application.
        state: Value Jamendo sends back unchanged, from ``new_state``.

    Returns:
        The authorization URL.
    """
    params = {
        "client_id": settings.client_id,
        "response_type": _RESPONSE_TYPE,
        "scope": _SCOPE,
        "state": state,
    }
    if settings.redirect_uri:
        params["redirect_uri"] = settings.redirect_uri
    return f"{_AUTHORIZE_URL}?{urlencode(params)}"


def new_state(secret: str, now: float) -> str:
    """Create a state value for one login attempt.

    Args:
        secret: Jamendo client secret, used as the signing key.
        now: Current Unix time.

    Returns:
        The creation time, a random nonce, and their signature.
    """
    payload = _STATE_SEPARATOR.join((str(int(now)), secrets.token_urlsafe(_STATE_NONCE_BYTES)))
    return _STATE_SEPARATOR.join((payload, _signature(secret, payload)))


def state_is_valid(secret: str, state: str, now: float) -> bool:
    """Check that a returned state was issued by this app in the last few minutes.

    Args:
        secret: Jamendo client secret, used as the signing key.
        state: State value from the redirect.
        now: Current Unix time.

    Returns:
        True when the signature matches and the state is not too old.
    """
    parts = state.split(_STATE_SEPARATOR)
    if len(parts) != _STATE_PARTS or not parts[0].isdigit():
        return False
    issued, nonce, signature = parts
    expected = _signature(secret, _STATE_SEPARATOR.join((issued, nonce)))
    if not hmac.compare_digest(expected, signature):
        return False
    return 0 <= now - int(issued) <= STATE_MAX_AGE_SECONDS


class JamendoOAuth:
    """Client for Jamendo's OAuth2 token endpoint."""

    def __init__(
        self,
        settings: OAuthSettings,
        *,
        http: httpx.Client | None = None,
        grant_url: str = _GRANT_URL,
    ) -> None:
        """Open a client for the given application credentials.

        Args:
            settings: Credentials of the Jamendo application.
            http: HTTP client to reuse; a new one is created and owned when omitted.
            grant_url: URL of the token endpoint.

        Raises:
            JamendoError: If the client secret is blank.
        """
        if not settings.client_secret.strip():
            raise JamendoError(_NO_CLIENT_CREDENTIALS)
        self._settings = settings
        self._http = httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS) if http is None else http
        self._owns_http = http is None
        self._grant_url = grant_url

    def close(self) -> None:
        """Close the HTTP client when this object created it."""
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> Self:
        """Return this client for use in a with-statement.

        Returns:
            This client.
        """
        return self

    def __exit__(self, *_exc: object) -> None:
        """Close the owned HTTP client.

        Args:
            *_exc: Exception details, ignored.
        """
        self.close()

    def exchange_code(self, code: str, now: float) -> AccessToken:
        """Trade the authorization code from the redirect for tokens.

        Args:
            code: Authorization code Jamendo sent back; it expires after 30 seconds.
            now: Current Unix time.

        Returns:
            The user's tokens.

        Raises:
            JamendoError: If the code is blank.
        """
        stripped = code.strip()
        if not stripped:
            raise JamendoError(_MISSING_CODE)
        fields = {"grant_type": _AUTHORIZATION_GRANT, "code": stripped}
        if self._settings.redirect_uri:
            fields["redirect_uri"] = self._settings.redirect_uri
        return _parse_token(self._grant(fields), now, previous_refresh="")

    def refresh(self, token: AccessToken, now: float) -> AccessToken:
        """Obtain a new access token with the refresh token.

        Args:
            token: The user's current tokens.
            now: Current Unix time.

        Returns:
            The new tokens; Jamendo replaces the refresh token as well.

        Raises:
            JamendoError: If there is no refresh token.
        """
        if not token.refresh_token:
            raise JamendoError(_LOGIN_FAILED)
        fields = {"grant_type": _REFRESH_GRANT, "refresh_token": token.refresh_token}
        return _parse_token(self._grant(fields), now, previous_refresh=token.refresh_token)

    def _grant(self, fields: Mapping[str, str]) -> dict[str, object] | None:
        """Post to the token endpoint.

        The request carries the client secret, so redirects are never followed.

        Args:
            fields: Grant-specific form fields.

        Returns:
            The decoded response, or None when it is not a JSON object.

        Raises:
            JamendoError: If the endpoint is not on Jamendo, cannot be reached, or refuses.
        """
        if not is_jamendo_media_url(self._grant_url):
            raise JamendoError(UNEXPECTED_HOST)
        data = {
            "client_id": self._settings.client_id,
            "client_secret": self._settings.client_secret,
            **fields,
        }
        try:
            response = self._http.post(self._grant_url, data=data, follow_redirects=False)
        except httpx.HTTPError as exc:
            raise JamendoError(UNREACHABLE) from exc
        payload = _json_object(response.content)
        if not response.is_success:
            raise JamendoError(_failure(payload))
        return payload


def _login_key(login_id: str) -> str:
    """Return the key a login is stored under.

    Args:
        login_id: Login id from the browser.

    Returns:
        The hex SHA-256 of the id.
    """
    return hashlib.sha256(login_id.encode()).hexdigest()


def _signature(secret: str, payload: str) -> str:
    """Sign a state payload.

    Args:
        secret: Jamendo client secret.
        payload: Creation time and nonce.

    Returns:
        The hex HMAC-SHA256 of the payload under a key derived from the secret.
    """
    key = hashlib.sha256(_STATE_CONTEXT + secret.encode()).digest()
    return hmac.new(key, payload.encode(), hashlib.sha256).hexdigest()


def _json_object(body: bytes) -> dict[str, object] | None:
    """Decode a response body that should be a JSON object.

    Args:
        body: Raw response body.

    Returns:
        The object, or None when the body is not a JSON object.
    """
    try:
        return read_object(json.loads(body))
    except ValueError:
        return None


def _parse_token(
    payload: dict[str, object] | None,
    now: float,
    *,
    previous_refresh: str,
) -> AccessToken:
    """Read the tokens from a token endpoint response.

    Args:
        payload: Decoded response.
        now: Current Unix time.
        previous_refresh: Refresh token to keep if the response has no new one.

    Returns:
        The tokens.

    Raises:
        JamendoError: If the response has no access token.
    """
    access = None if payload is None else read_text(payload.get("access_token"))
    if payload is None or access is None:
        raise JamendoError(_failure(payload))
    lifetime = read_int(payload.get("expires_in"))
    return AccessToken(
        access_token=access,
        refresh_token=read_text(payload.get("refresh_token")) or previous_refresh,
        expires_at=now + (_DEFAULT_TOKEN_LIFETIME_SECONDS if lifetime is None else lifetime),
        scope=read_text(payload.get("scope")) or "",
    )


def _failure(payload: Mapping[str, object] | None) -> str:
    """Describe why the token endpoint refused a request.

    Args:
        payload: Decoded response, or None.

    Returns:
        The generic login failure message with Jamendo's explanation when it gave one.
    """
    if payload is None:
        return _LOGIN_FAILED
    headers = read_object(payload.get("headers")) or {}
    reason = (
        read_text(payload.get("error_description"))
        or read_text(payload.get("error"))
        or read_text(headers.get("error_message"))
    )
    return _LOGIN_FAILED if reason is None else f"{_LOGIN_FAILED} {reason}"
