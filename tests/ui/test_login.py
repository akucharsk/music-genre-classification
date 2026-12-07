# Copyright (C) 2026 Antoni Kucharski
"""App tests of logging in to Jamendo, staying logged in, and logging out."""

from __future__ import annotations

import re
import time
from dataclasses import replace

import pytest

from music_genre_classification.jamendo.accounts import Account
from music_genre_classification.jamendo.errors import UNREACHABLE, JamendoError
from music_genre_classification.jamendo.oauth import AccessToken, new_state
from tests.ui.apptest import ACCOUNT_KEY, app, clickable
from tests.ui.fakes import SECRET, Browser, FakeJamendo, FakeOAuth, sample_account

pytestmark = pytest.mark.usefixtures("jamendo")

COOKIE_READER_KEY = "jamendo-login-cookie"


def test_login_link_starts_oauth_in_a_new_tab() -> None:
    """With a client secret, the sidebar opens Jamendo's authorization page in a new tab."""
    at = app().run()

    link = next(item.value for item in at.sidebar.html if "oauth/authorize" in item.value)
    assert not at.exception
    assert 'target="_blank"' in link
    assert "window.open(link.href" in link
    assert "client_id=test-client&amp;" in link
    assert "scope=music" in link
    assert "state=" in link


def test_oauth_redirect_logs_the_user_in() -> None:
    """Coming back from Jamendo with a valid state exchanges the code and shows the user."""
    at = app()
    at.query_params["code"] = "the-code"
    at.query_params["state"] = new_state(SECRET, time.time())
    at.run()

    assert not at.exception
    assert FakeOAuth.exchanged == ["the-code"]
    assert any(item.value == "Logged in as Listener" for item in at.sidebar.text)
    account = at.session_state[ACCOUNT_KEY]
    assert isinstance(account, Account)
    assert account.token.access_token == "fresh-access"
    assert FakeJamendo.calls == [("current_user", "fresh-access")]


def test_oauth_redirect_with_a_forged_state_is_refused() -> None:
    """A state this app did not sign never reaches the token endpoint."""
    at = app()
    at.query_params["code"] = "stolen-code"
    at.query_params["state"] = "1.2.3"
    at.run()

    assert not at.exception
    assert FakeOAuth.exchanged == []
    assert any("expired or was not issued" in item.value for item in at.sidebar.error)
    assert ACCOUNT_KEY not in at.session_state


def test_cancelled_login_is_reported() -> None:
    """When the user declines on Jamendo, the app says so instead of logging in."""
    at = app()
    at.query_params["error"] = "access_denied"
    at.run()

    assert not at.exception
    assert any("cancelled" in item.value for item in at.sidebar.error)


def test_expiring_tokens_are_refreshed() -> None:
    """An access token about to expire is renewed before anything uses it."""
    at = app()
    at.session_state[ACCOUNT_KEY] = sample_account(expires_at=time.time() + 10)
    at.run()

    assert not at.exception
    assert FakeOAuth.refreshed == ["old-refresh"]
    assert at.session_state[ACCOUNT_KEY].token.access_token == "renewed-access"


def test_log_out_forgets_the_account() -> None:
    """Logging out removes the account and offers the login link again."""
    at = app()
    at.session_state[ACCOUNT_KEY] = sample_account()
    at.run()
    clickable(at.sidebar.button, "Log out").click().run()

    assert not at.exception
    assert ACCOUNT_KEY not in at.session_state
    assert any("oauth/authorize" in item.value for item in at.sidebar.html)


def test_login_survives_a_page_reload(browser: Browser) -> None:
    """A login sets a cookie, and a reloaded page with that cookie is still logged in."""
    login_id = _log_in_through_jamendo()
    assert browser.store.load(login_id, time.time()) is not None

    browser.cookie = login_id
    reloaded = app().run()

    assert not reloaded.exception
    assert FakeOAuth.exchanged == ["the-code"]
    assert any(item.value == "Logged in as Listener" for item in reloaded.sidebar.text)
    assert reloaded.session_state[ACCOUNT_KEY].token.access_token == "fresh-access"


def test_login_survives_a_reload_when_only_the_page_sees_the_cookie(browser: Browser) -> None:
    """Behind a proxy that drops cookies, the page reports the cookie and the login carries on."""
    login_id = _log_in_through_jamendo()
    assert browser.cookie is None

    reloaded = app()
    reloaded.session_state[COOKIE_READER_KEY] = {"login_id": login_id}
    reloaded.run()

    assert not reloaded.exception
    assert any(item.value == "Logged in as Listener" for item in reloaded.sidebar.text)


def test_log_out_ends_the_login_for_reloaded_pages(browser: Browser) -> None:
    """Logging out deletes the cookie and the saved login, so an old cookie stops working."""
    login_id = _log_in_through_jamendo()
    browser.cookie = login_id
    at = app().run()
    clickable(at.sidebar.button, "Log out").click().run()

    assert not at.exception
    assert browser.store.load(login_id, time.time()) is None
    assert any("jamendo_login=; Path=/; Max-Age=0" in item.value for item in at.sidebar.html)

    reloaded = app().run()

    assert not reloaded.exception
    assert ACCOUNT_KEY not in reloaded.session_state
    assert any("oauth/authorize" in item.value for item in reloaded.sidebar.html)


def test_refreshed_tokens_are_shared_with_other_tabs(browser: Browser) -> None:
    """A tab that refreshes the tokens saves them, so other tabs use the new ones."""
    browser.cookie = browser.store.save(sample_account(expires_at=time.time() + 10), time.time())
    first_tab = app().run()
    second_tab = app().run()

    assert not first_tab.exception
    assert not second_tab.exception
    assert FakeOAuth.refreshed == ["old-refresh"]
    assert second_tab.session_state[ACCOUNT_KEY].token.access_token == "renewed-access"


def test_a_refresh_lost_to_another_tab_uses_that_tabs_tokens(
    browser: Browser, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When another tab used the refresh token first, its new tokens are taken over."""
    browser.cookie = browser.store.save(sample_account(expires_at=time.time() + 10), time.time())
    login_id = browser.cookie

    def refresh_after_another_tab(_self: FakeOAuth, _token: AccessToken, now: float) -> None:
        fresh = AccessToken("other-tab-access", "other-tab-refresh", now + 7200, "music")
        browser.store.update(login_id, replace(sample_account(), token=fresh))
        raise JamendoError(UNREACHABLE)

    monkeypatch.setattr(FakeOAuth, "refresh", refresh_after_another_tab)
    at = app().run()

    assert not at.exception
    assert not at.sidebar.warning
    assert at.session_state[ACCOUNT_KEY].token.access_token == "other-tab-access"


def test_a_failed_refresh_ends_the_saved_login(
    browser: Browser, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When Jamendo refuses the refresh, the user is logged out everywhere."""
    browser.cookie = browser.store.save(sample_account(expires_at=time.time() + 10), time.time())

    def refuse(_self: FakeOAuth, _token: AccessToken, _now: float) -> None:
        raise JamendoError(UNREACHABLE)

    monkeypatch.setattr(FakeOAuth, "refresh", refuse)
    at = app().run()

    assert not at.exception
    assert any("session expired" in item.value for item in at.sidebar.warning)
    assert browser.store.load(browser.cookie, time.time()) is None
    assert ACCOUNT_KEY not in at.session_state


def test_log_out_in_one_tab_logs_out_the_others(browser: Browser) -> None:
    """Tabs sharing a login all end it when one of them logs out."""
    browser.cookie = browser.store.save(sample_account(), time.time())
    first_tab = app().run()
    second_tab = app().run()
    clickable(first_tab.sidebar.button, "Log out").click().run()
    second_tab.run()

    assert not second_tab.exception
    assert ACCOUNT_KEY not in second_tab.session_state
    assert any("oauth/authorize" in item.value for item in second_tab.sidebar.html)


def _log_in_through_jamendo() -> str:
    """Come back from Jamendo with a valid code and return the login id set in the cookie.

    Returns:
        The login id.
    """
    at = app()
    at.query_params["code"] = "the-code"
    at.query_params["state"] = new_state(SECRET, time.time())
    at.run()
    assert not at.exception
    scripts = [item.value for item in at.sidebar.html]
    found = re.search(r"jamendo_login=([\w-]+); Path=/; Max-Age=\d+; SameSite=Lax", scripts[0])
    assert found is not None
    assert 'postMessage("logged-in")' in scripts[0]
    return found.group(1)
