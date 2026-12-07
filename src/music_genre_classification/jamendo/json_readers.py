# Copyright (C) 2026 Antoni Kucharski
"""Lenient readers for the loosely typed values in Jamendo JSON documents."""

from __future__ import annotations

from typing import cast

_TRUE_TEXT = "true"


def read_text(value: object) -> str | None:
    """Read a non-blank string, accepting integers.

    Args:
        value: Raw value.

    Returns:
        The stripped text, or None when the value is blank or not text or a number.
    """
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return None


def read_int(value: object) -> int | None:
    """Read a whole number that may be sent as text.

    Args:
        value: Raw value.

    Returns:
        The number, or None when the value is not one.
    """
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return None


def read_flag(value: object) -> bool:
    """Read a boolean flag that may be sent as text.

    Args:
        value: Raw value.

    Returns:
        True for ``True`` or the text "true", otherwise False.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() == _TRUE_TEXT
    return False


def read_object(value: object) -> dict[str, object] | None:
    """Read a JSON object.

    Args:
        value: Raw value.

    Returns:
        The object keeping only string keys, or None when the value is not an object.
    """
    if not isinstance(value, dict):
        return None
    parsed: dict[str, object] = {}
    for key, item in value.items():
        if isinstance(key, str):
            parsed[key] = cast("object", item)
    return parsed


def read_list(value: object) -> list[object] | None:
    """Read a JSON array.

    Args:
        value: Raw value.

    Returns:
        The items of the array, or None when the value is not an array.
    """
    if not isinstance(value, list):
        return None
    return [cast("object", item) for item in value]
