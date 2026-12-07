# Copyright (C) 2026 Antoni Kucharski
"""Read the envelope of Jamendo API responses: status, error message, results, and counts.

Every API response is a JSON object with a ``headers`` object, reporting the status and the
number of matches, and, for reads, a ``results`` array.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from music_genre_classification.jamendo.errors import UNREACHABLE, JamendoError
from music_genre_classification.jamendo.json_readers import (
    read_int,
    read_list,
    read_object,
    read_text,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    import httpx

type Headers = Mapping[str, object]

_SUCCESS_STATUS = "success"
# Jamendo's error code for a client id it does not accept. Write endpoints answer with it
# before looking at the access token when the client id may not write.
_CLIENT_NOT_AUTHORIZED_CODE = 5
_REQUEST_FAILED = "Jamendo request failed."
_INVALID_JSON = "Jamendo returned invalid JSON."
_INVALID_RESPONSE = "Jamendo returned an unexpected response."
_WRITE_NOT_ALLOWED = (
    "Jamendo refused to let this app change your account: it did not accept the app's "
    "client id for write requests. The app owner should check at devportal.jamendo.com "
    "that this client id has the Read & Write plan, or ask Jamendo (api@jamendo.com)."
)


def successful_body(response: httpx.Response) -> bytes:
    """Return the body of a successful HTTP response.

    Args:
        response: Response from Jamendo.

    Returns:
        The response body.

    Raises:
        JamendoError: With Jamendo's explanation when it gave one, if the status is an error.
    """
    if response.is_success:
        return response.content
    try:
        payload = read_object(json.loads(response.content))
    except ValueError:
        payload = None
    headers = read_object(payload.get("headers")) if payload is not None else None
    message = read_text(headers.get("error_message")) if headers is not None else None
    raise JamendoError(message or UNREACHABLE)


def read_results(body: bytes) -> tuple[Headers, list[object]]:
    """Read the response of a read endpoint.

    Args:
        body: Response body.

    Returns:
        The ``headers`` object and the ``results`` array.

    Raises:
        JamendoError: If the response is malformed or reports a failure.
    """
    payload = _decode(body)
    headers = _headers(payload)
    _raise_for_status(headers)
    results = read_list(payload.get("results"))
    if results is None:
        raise JamendoError(_INVALID_RESPONSE)
    return headers, results


def check_write(body: bytes) -> None:
    """Check the response of a write endpoint.

    Args:
        body: Response body.

    Raises:
        JamendoError: If the response is malformed or reports a failure; a refusal of the
            client id explains how to get write access.
    """
    headers = _headers(_decode(body))
    if not _succeeded(headers) and read_int(headers.get("code")) == _CLIENT_NOT_AUTHORIZED_CODE:
        raise JamendoError(_WRITE_NOT_ALLOWED)
    _raise_for_status(headers)


def match_count(headers: Headers, fallback: int) -> int:
    """Read how many results match the whole search, not only the returned page.

    Args:
        headers: The ``headers`` object of the response.
        fallback: Value to use when the count is missing or invalid.

    Returns:
        The number of matches.
    """
    count = read_int(headers.get("results_fullcount"))
    return fallback if count is None or count < 0 else count


def _decode(body: bytes) -> dict[str, object]:
    """Parse a response body as a JSON object.

    Args:
        body: Response body.

    Returns:
        The decoded object.

    Raises:
        JamendoError: If the body is not valid JSON or not an object.
    """
    try:
        payload = read_object(json.loads(body))
    except ValueError as error:
        raise JamendoError(_INVALID_JSON) from error
    if payload is None:
        raise JamendoError(_INVALID_RESPONSE)
    return payload


def _headers(payload: Mapping[str, object]) -> Headers:
    """Return the ``headers`` object of a response.

    Args:
        payload: Decoded response.

    Returns:
        The headers.

    Raises:
        JamendoError: If the response has no headers object.
    """
    headers = read_object(payload.get("headers"))
    if headers is None:
        raise JamendoError(_INVALID_RESPONSE)
    return headers


def _succeeded(headers: Headers) -> bool:
    """Check whether a response reports success.

    Args:
        headers: The ``headers`` object of the response.

    Returns:
        True when the status is a success.
    """
    return headers.get("status") == _SUCCESS_STATUS


def _raise_for_status(headers: Headers) -> None:
    """Raise when a response reports a failure.

    Args:
        headers: The ``headers`` object of the response.

    Raises:
        JamendoError: With Jamendo's message, or a generic one, if the status is not a success.
    """
    if not _succeeded(headers):
        raise JamendoError(read_text(headers.get("error_message")) or _REQUEST_FAILED)
