# Copyright (C) 2026 Antoni Kucharski
"""Fixtures that isolate the app tests from real settings, models, logins, and Jamendo."""

from __future__ import annotations

import pytest

from music_genre_classification.classifiers import registry
from music_genre_classification.jamendo.accounts import LoginStore
from tests.ui.fakes import SECRET, Browser, FakeClassifier, FakeJamendo, FakeOAuth


@pytest.fixture
def browser(monkeypatch: pytest.MonkeyPatch) -> Browser:
    """Give each test an empty login store and a browser without a login cookie.

    Returns:
        The store and cookie the app sees.
    """
    state = Browser(LoginStore())
    monkeypatch.setattr(
        "music_genre_classification.ui.jamendo.login._login_store", lambda: state.store
    )
    monkeypatch.setattr(
        "music_genre_classification.ui.jamendo.browser._sent_login_id", lambda: state.cookie
    )
    return state


@pytest.fixture
def _no_jamendo_login(monkeypatch: pytest.MonkeyPatch, browser: Browser) -> None:
    """Start without Jamendo login settings, with fresh fakes and no saved login."""
    assert browser.cookie is None
    # Reading the developer's secrets.toml would also copy its values into the environment.
    monkeypatch.setattr("music_genre_classification.ui.settings._secret", lambda _name: None)
    monkeypatch.delenv("JAMENDO_CLIENT_SECRET", raising=False)
    monkeypatch.delenv("JAMENDO_REDIRECT_URI", raising=False)
    FakeJamendo.reset()
    FakeOAuth.reset()


@pytest.fixture
def _jamendo_client(monkeypatch: pytest.MonkeyPatch, _no_jamendo_login: None) -> None:
    """Configure a Jamendo client id, without login, and replace the API client with a fake."""
    monkeypatch.setenv("JAMENDO_CLIENT_ID", "test-client")
    monkeypatch.setattr("music_genre_classification.jamendo.client.JamendoClient", FakeJamendo)


@pytest.fixture
def jamendo(monkeypatch: pytest.MonkeyPatch, _jamendo_client: None) -> None:
    """Configure Jamendo login as well, and replace the token endpoint with a fake."""
    monkeypatch.setenv("JAMENDO_CLIENT_SECRET", SECRET)
    monkeypatch.setattr("music_genre_classification.jamendo.oauth.JamendoOAuth", FakeOAuth)


@pytest.fixture
def fake_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Register a trained model that always predicts jazz."""
    monkeypatch.setitem(registry.CLASSIFIERS, FakeClassifier.name, FakeClassifier)
    monkeypatch.setattr(registry, "available_models", lambda *_args: [FakeClassifier.name])
