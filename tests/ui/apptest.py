# Copyright (C) 2026 Antoni Kucharski
"""Running the Streamlit app in tests, and finding the widgets to operate in it."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from streamlit.testing.v1 import AppTest

if TYPE_CHECKING:
    from collections.abc import Iterable

APP_PATH = Path(__file__).parents[2] / "src" / "music_genre_classification" / "ui" / "app.py"
APP_TIMEOUT_SECONDS = 30
ACCOUNT_KEY = "jamendo_account"
TABS_KEY = "main-tabs"


class Field(Protocol):
    """Text inputs the tests fill in."""

    label: str

    def set_value(self, value: str) -> object:
        """Set the field value."""


class Runnable(Protocol):
    """A control that can rerun the Streamlit script."""

    def run(self, *, timeout: float | None = None) -> object:
        """Execute the script."""


class Clickable(Protocol):
    """Buttons the tests press."""

    label: str

    def click(self) -> Runnable:
        """Press the button."""


class Toggle(Protocol):
    """Toggles the tests switch on."""

    label: str

    def set_value(self, value: bool) -> Runnable:  # ruff: ignore[boolean-type-hint-positional-argument]
        """Set the toggle state."""


def app() -> AppTest:
    """Load the app without running it yet.

    Returns:
        The app, ready for session state and query parameters to be set before its first run.
    """
    return AppTest.from_file(str(APP_PATH), default_timeout=APP_TIMEOUT_SECONDS)


def labeled(items: Iterable[Field], label: str) -> Field:
    """Find a text input by its label.

    Args:
        items: Inputs to look through.
        label: Label of the input.

    Returns:
        The first input with that label.
    """
    return next(item for item in items if item.label == label)


def clickable(items: Iterable[Clickable], label: str) -> Clickable:
    """Find a button by its label.

    Args:
        items: Buttons to look through.
        label: Label of the button.

    Returns:
        The first button with that label.
    """
    return next(item for item in items if item.label == label)


def labeled_toggle(at: AppTest, label: str) -> Toggle:
    """Find a toggle of the app by its label.

    Args:
        at: The running app.
        label: Label of the toggle.

    Returns:
        The first toggle with that label.
    """
    toggles: Iterable[Toggle] = at.toggle
    return next(item for item in toggles if item.label == label)
