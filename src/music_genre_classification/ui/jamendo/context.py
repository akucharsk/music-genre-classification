# Copyright (C) 2026 Antoni Kucharski
"""What every Jamendo view needs to talk to the API on behalf of the current user."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from music_genre_classification.jamendo import client as jamendo_client
from music_genre_classification.jamendo.queries import PageRequest
from music_genre_classification.ui.jamendo.memo import remembered

if TYPE_CHECKING:
    from collections.abc import Callable

    from music_genre_classification.jamendo.accounts import Account
    from music_genre_classification.jamendo.audio import AudioFormat
    from music_genre_classification.jamendo.client import JamendoClient
    from music_genre_classification.jamendo.queries import TrackOrder


@dataclass(frozen=True, slots=True)
class JamendoContext:
    """The client id, audio format, and logged-in user every Jamendo view works with.

    Attributes:
        client_id: Jamendo client id.
        audio_format: Jamendo audio format code of the playback and downloads.
        account: The logged-in user, or None when nobody is logged in.
    """

    client_id: str
    audio_format: AudioFormat = "mp32"
    account: Account | None = None

    def page(self, limit: int, order: TrackOrder = "relevance") -> PageRequest:
        """Return a first-page request in this context's audio format.

        Args:
            limit: Maximum number of results.
            order: Jamendo sort order.

        Returns:
            The page request.
        """
        return PageRequest(order=order, audio_format=self.audio_format, limit=limit)

    def fetch[T](self, request: Callable[[JamendoClient], T]) -> T:
        """Open a Jamendo client, make one request with it, and close it.

        Args:
            request: Function that makes the request with the client.

        Returns:
            What the request returned.
        """
        with open_client(self.client_id) as client:
            return request(client)

    def fetch_once[T](self, memo_key: str, request: Callable[[JamendoClient], T]) -> T:
        """Make a request the first time it is needed in this browser session.

        Args:
            memo_key: Name the result is remembered under; see ``memo.remembered``.
            request: Function that makes the request with a client.

        Returns:
            The remembered or freshly fetched result.
        """
        return remembered(memo_key, lambda: self.fetch(request))


def open_client(client_id: str) -> JamendoClient:
    """Open a Jamendo client; the class is looked up at call time so tests can swap it.

    Args:
        client_id: Jamendo client id.

    Returns:
        A new client to use in a with-statement.
    """
    return jamendo_client.JamendoClient(client_id)
