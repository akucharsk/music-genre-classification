# Copyright (C) 2026 Antoni Kucharski
"""HTTP plumbing shared by the Jamendo clients."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Self

import httpx

from music_genre_classification.jamendo.errors import UNEXPECTED_HOST, UNREACHABLE, JamendoError
from music_genre_classification.jamendo.urls import is_jamendo_url

if TYPE_CHECKING:
    from collections.abc import Mapping

_REQUEST_TIMEOUT_SECONDS = 60.0


class JamendoTransport:
    """Base of the Jamendo clients, which only ever send requests to Jamendo hosts.

    A client owns its HTTP connection unless one is passed in, and closes the owned one when
    it is closed or leaves a with-statement.
    """

    def __init__(self, http: httpx.Client | None = None) -> None:
        """Use the given HTTP client, or create and own a new one.

        Args:
            http: HTTP client to reuse; a new one is created and owned when omitted.
        """
        self._http = httpx.Client(timeout=_REQUEST_TIMEOUT_SECONDS) if http is None else http
        self._owns_http = http is None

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

    def _request(
        self,
        method: Literal["GET", "POST"],
        url: str,
        *,
        params: Mapping[str, str] | None = None,
        data: Mapping[str, str] | None = None,
    ) -> httpx.Response:
        """Send a request to a Jamendo URL.

        POST requests carry a secret, either an access token or the client secret, so they never
        follow redirects. GET requests may, as long as they end up on Jamendo.

        Args:
            method: HTTP method.
            url: Jamendo API or media URL.
            params: Query parameters to send, if any.
            data: Form fields to send, if any.

        Returns:
            The response, whatever its status.

        Raises:
            JamendoError: If the URL or its redirect target is not on Jamendo, or Jamendo cannot
                be reached.
        """
        if not is_jamendo_url(url):
            raise JamendoError(UNEXPECTED_HOST)
        try:
            response = self._http.request(
                method, url, params=params, data=data, follow_redirects=method == "GET"
            )
        except httpx.HTTPError as error:
            raise JamendoError(UNREACHABLE) from error
        if not is_jamendo_url(str(response.url)):
            raise JamendoError(UNEXPECTED_HOST)
        return response
