# Copyright (C) 2026 Antoni Kucharski
"""The error every failed Jamendo request raises, and the messages the clients share."""

from __future__ import annotations

UNREACHABLE = "Could not reach Jamendo."
UNEXPECTED_HOST = "Refusing a URL that is not on Jamendo."
UNSUPPORTED_FORMAT = "Unsupported audio format."


class JamendoError(Exception):
    """A Jamendo request could not be completed; the message is fit to show to the user."""
