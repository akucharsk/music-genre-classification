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
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from urllib.parse import urlencode

from music_genre_classification.jamendo.errors import JamendoError
from music_genre_classification.jamendo.json_readers import read_int, read_object, read_text
from music_genre_classification.jamendo.transport import JamendoTransport
from music_genre_classification.jamendo.urls import API_ROOT

if TYPE_CHECKING:
    from collections.abc import Mapping

    import httpx

_AUTHORIZE_URL = f"{API_ROOT}/oauth/authorize"
_GRANT_URL = f"{API_ROOT}/oauth/grant"
_SCOPE = "music"
_RESPONSE_TYPE = "code"
_AUTHORIZATION_GRANT = "authorization_code"
_REFRESH_GRANT = "refresh_token"
STATE_MAX_AGE_SECONDS = 600
_STATE_NONCE_BYTES = 16
_STATE_SEPARATOR = "."
_STATE_CONTEXT = b"music-genre-classification/jamendo-oauth-state"
_REFRESH_MARGIN_SECONDS = 60
_DEFAULT_TOKEN_LIFETIME_SECONDS = 7200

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
    match state.split(_STATE_SEPARATOR):
        case [issued, nonce, signature] if issued.isdigit():
            expected = _signature(secret, _STATE_SEPARATOR.join((issued, nonce)))
            fresh = 0 <= now - int(issued) <= STATE_MAX_AGE_SECONDS
            return hmac.compare_digest(expected, signature) and fresh
        case _:
            return False


class JamendoOAuth(JamendoTransport):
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
        super().__init__(http)
        self._settings = settings
        self._grant_url = grant_url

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
        """Post to the token endpoint; the request carries the client secret.

        Args:
            fields: Grant-specific form fields.

        Returns:
            The decoded response, or None when it is not a JSON object.

        Raises:
            JamendoError: If the endpoint refuses the grant.
        """
        data = {
            "client_id": self._settings.client_id,
            "client_secret": self._settings.client_secret,
            **fields,
        }
        response = self._request("POST", self._grant_url, data=data)
        payload = _json_object(response.content)
        if not response.is_success:
            raise JamendoError(_failure(payload))
        return payload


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
    payload: Mapping[str, object] | None,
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
