# Copyright (C) 2026 Antoni Kucharski
"""Values fetched from Jamendo, remembered for the rest of the browser session.

Streamlit reruns the whole page on every interaction; remembering keeps Jamendo from being asked
for the same listing again each time.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import streamlit as st

if TYPE_CHECKING:
    from collections.abc import Callable

LIBRARY_PREFIX = "library:"  # starts the keys of everything loaded for the logged-in user
_MEMO_KEY = "jamendo_memo"


def remembered[T](key: str, load: Callable[[], T]) -> T:
    """Return a value loaded earlier in this browser session, loading it the first time.

    Failed loads are not remembered.

    Args:
        key: Name of the value; keys starting with ``LIBRARY_PREFIX`` belong to the user.
        load: Function that fetches the value.

    Returns:
        The remembered or freshly loaded value.
    """
    memo = _memo()
    if key not in memo:
        memo[key] = load()
    return cast("T", memo[key])


def forget(prefix: str) -> None:
    """Drop the remembered values whose keys start with a prefix.

    Args:
        prefix: Key prefix, e.g. ``LIBRARY_PREFIX`` after the user's library changed.
    """
    memo = _memo()
    for key in [key for key in memo if key.startswith(prefix)]:
        del memo[key]


def _memo() -> dict[str, object]:
    """Return this session's remembered values, creating the store on first use.

    Returns:
        The values by key.
    """
    memo = st.session_state.get(_MEMO_KEY)
    if not isinstance(memo, dict):
        memo = {}
        st.session_state[_MEMO_KEY] = memo
    return cast("dict[str, object]", memo)
