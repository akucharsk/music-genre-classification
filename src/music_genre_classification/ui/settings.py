# Copyright (C) 2026 Antoni Kucharski
"""App settings, read from the environment or from Streamlit secrets."""

from __future__ import annotations

import os

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError


def read_setting(name: str) -> str | None:
    """Read a setting from the environment, falling back to Streamlit secrets.

    Args:
        name: Setting name, e.g. ``JAMENDO_CLIENT_ID``.

    Returns:
        The first non-blank value, or None when it is unset.
    """
    return configured_value(os.environ.get(name), _secret(name))


def configured_value(*candidates: object) -> str | None:
    """Return the first non-blank string among setting candidates.

    Args:
        *candidates: Possible values, e.g. from the environment or secrets.

    Returns:
        The first non-blank candidate without surrounding whitespace, or None.
    """
    texts = (candidate.strip() for candidate in candidates if isinstance(candidate, str))
    return next((text for text in texts if text), None)


def _secret(name: str) -> object:
    """Read a value from Streamlit secrets.

    Args:
        name: Secret name.

    Returns:
        The secret value, or None when secrets or the key are missing.
    """
    try:
        return st.secrets[name]
    except (KeyError, StreamlitSecretNotFoundError):
        return None
