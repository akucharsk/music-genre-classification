# Copyright (C) 2026 Antoni Kucharski
"""Tests for reading app settings."""

from __future__ import annotations

from music_genre_classification.ui.settings import configured_value


def test_configured_value_prefers_the_first_non_empty_string() -> None:
    """Environment and secrets values are trimmed, and blanks are skipped."""
    assert configured_value("  ", " secret ") == "secret"
    assert configured_value(None, 12, "") is None
