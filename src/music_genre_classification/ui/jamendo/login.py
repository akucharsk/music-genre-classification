# Copyright (C) 2026 Antoni Kucharski
"""Jamendo login in the sidebar: the OAuth redirect, token refresh, and logging out.

Logins are kept on the server in a ``LoginStore`` shared by every session, and the browser
holds the id of its login in a cookie (see ``browser``), so a reloaded page or a new tab stays
logged in.
"""

from __future__ import annotations

import time
from dataclasses import replace

import streamlit as st

from music_genre_classification.jamendo import oauth
from music_genre_classification.jamendo.accounts import Account, LoginStore
from music_genre_classification.jamendo.errors import JamendoError
from music_genre_classification.jamendo.oauth import OAuthSettings
from music_genre_classification.jamendo.urls import is_jamendo_url
from music_genre_classification.ui.jamendo.browser import (
    browser_login_id,
    delete_login_cookie,
    read_page_cookie,
    render_login_link,
    save_login_cookie,
)
from music_genre_classification.ui.jamendo.context import open_client
from music_genre_classification.ui.jamendo.memo import LIBRARY_PREFIX, forget
from music_genre_classification.ui.settings import read_setting

_LOGIN_CREDENTIAL_SETTING = "JAMENDO_CLIENT_SECRET"
_REDIRECT_URI_SETTING = "JAMENDO_REDIRECT_URI"
_ACCOUNT_KEY = "jamendo_account"
_LOGIN_ID_KEY = "jamendo_login_id"
_LOGGED_OUT_KEY = "jamendo_logged_out"
_OAUTH_PARAMS = ("code", "state", "error", "error_description")
_AVATAR_WIDTH = 64
_LOGIN_HELP = (
    "Set `JAMENDO_CLIENT_SECRET` to log in with your Jamendo account and get your favorites, "
    "followed artists, albums, playlists, and recommendations."
)
_LOGIN_CAPTION = "See your favorites, followed artists, albums, playlists, and recommendations."
_LOGIN_CANCELLED = "Jamendo login was cancelled or refused."
_STALE_LOGIN = "That Jamendo login link expired or was not issued by this app. Please log in again."
_SESSION_EXPIRED = "Your Jamendo session expired. Please log in again."


def render_account_sidebar(client_id: str) -> Account | None:
    """Show the Jamendo login state in the sidebar and finish a login in progress.

    Args:
        client_id: Jamendo client id.

    Returns:
        The logged-in user, or None when nobody is logged in.
    """
    st.sidebar.subheader("Jamendo account")
    secret = read_setting(_LOGIN_CREDENTIAL_SETTING)
    if secret is None:
        st.sidebar.caption(_LOGIN_HELP)
        return None
    settings = OAuthSettings(client_id, secret, read_setting(_REDIRECT_URI_SETTING))
    read_page_cookie()
    _complete_login(settings)
    account = _active_account(settings)
    if account is None:
        if browser_login_id() is not None or st.session_state.get(_LOGGED_OUT_KEY):
            delete_login_cookie()
        _render_login_link(settings)
        return None
    if _render_account_box(account):
        _log_out()
        st.rerun()
    return account


def _complete_login(settings: OAuthSettings) -> None:
    """Finish the login when Jamendo has just redirected the user back to the app.

    Args:
        settings: Credentials of the Jamendo application.
    """
    redirect = _take_redirect_params()
    if redirect is None:
        return
    code = redirect["code"]
    if redirect["error"] is not None or code is None:
        st.sidebar.error(_LOGIN_CANCELLED)
        return
    if not oauth.state_is_valid(settings.client_secret, redirect["state"] or "", time.time()):
        st.sidebar.error(_STALE_LOGIN)
        return
    try:
        account = _log_in(settings, code)
    except JamendoError as error:
        st.sidebar.error(str(error))
        return
    _start_login(account)


def _take_redirect_params() -> dict[str, str | None] | None:
    """Remove the parameters Jamendo's redirect added to the page URL, and return them.

    Returns:
        The OAuth parameters by name, or None when the page was not opened by a redirect.
    """
    params = {name: st.query_params.get(name) for name in _OAUTH_PARAMS}
    if params["code"] is None and params["error"] is None:
        return None
    for name in _OAUTH_PARAMS:
        if name in st.query_params:
            del st.query_params[name]
    return params


def _log_in(settings: OAuthSettings, code: str) -> Account:
    """Exchange the authorization code for tokens and load the user's profile.

    Args:
        settings: Credentials of the Jamendo application.
        code: Authorization code from the redirect.

    Returns:
        The logged-in user.
    """
    with oauth.JamendoOAuth(settings) as token_endpoint:
        token = token_endpoint.exchange_code(code, time.time())
    with open_client(settings.client_id) as client:
        user = client.current_user(token.access_token)
    return Account(user=user, token=token)


def _start_login(account: Account) -> None:
    """Keep a new login on the server and give the browser a cookie that leads back to it.

    Args:
        account: The user who just logged in.
    """
    store = _login_store()
    previous = st.session_state.get(_LOGIN_ID_KEY)
    if isinstance(previous, str):
        store.remove(previous)
    login_id = store.save(account, time.time())
    st.session_state[_LOGIN_ID_KEY] = login_id
    st.session_state[_ACCOUNT_KEY] = account
    st.session_state.pop(_LOGGED_OUT_KEY, None)
    forget(LIBRARY_PREFIX)
    save_login_cookie(login_id)


def _active_account(settings: OAuthSettings) -> Account | None:
    """Return the logged-in user, refreshing their access token when it is about to expire.

    Args:
        settings: Credentials of the Jamendo application.

    Returns:
        The logged-in user, or None when nobody is logged in or the session ended.
    """
    account = _current_account()
    if account is None or not account.token.needs_refresh(time.time()):
        return account
    try:
        with oauth.JamendoOAuth(settings) as token_endpoint:
            token = token_endpoint.refresh(account.token, time.time())
    except JamendoError:
        return _refreshed_elsewhere()
    refreshed = replace(account, token=token)
    st.session_state[_ACCOUNT_KEY] = refreshed
    login_id = st.session_state.get(_LOGIN_ID_KEY)
    if isinstance(login_id, str):
        _login_store().update(login_id, refreshed)
    return refreshed


def _refreshed_elsewhere() -> Account | None:
    """Recover from a failed token refresh, or log out.

    Every browser tab of one login shares its tokens, and Jamendo replaces the refresh token
    on each refresh, so another tab may have refreshed first.

    Returns:
        The account with the tokens another tab obtained, or None after logging out.
    """
    login_id = st.session_state.get(_LOGIN_ID_KEY)
    latest = _login_store().load(login_id, time.time()) if isinstance(login_id, str) else None
    if latest is not None and not latest.token.needs_refresh(time.time()):
        st.session_state[_ACCOUNT_KEY] = latest
        return latest
    _log_out()
    st.sidebar.warning(_SESSION_EXPIRED)
    return None


def _current_account() -> Account | None:
    """Return this session's account, as last saved in the login store.

    A new session, e.g. after the page was reloaded, picks up the login that the browser's
    cookie points to. A login that ended elsewhere, e.g. by logging out in another tab, ends
    this session's login too.

    Returns:
        The logged-in user, or None when nobody is logged in.
    """
    session_id = st.session_state.get(_LOGIN_ID_KEY)
    login_id = session_id if isinstance(session_id, str) else browser_login_id()
    if login_id is None:
        account = st.session_state.get(_ACCOUNT_KEY)
        return account if isinstance(account, Account) else None
    stored = _login_store().load(login_id, time.time())
    if stored is None:
        if session_id is not None:
            _log_out()
        return None
    st.session_state[_LOGIN_ID_KEY] = login_id
    st.session_state[_ACCOUNT_KEY] = stored
    return stored


def _log_out() -> None:
    """End the login on the server and forget the user and everything loaded for them."""
    login_id = st.session_state.pop(_LOGIN_ID_KEY, None)
    if isinstance(login_id, str):
        _login_store().remove(login_id)
    st.session_state[_LOGGED_OUT_KEY] = True
    st.session_state.pop(_ACCOUNT_KEY, None)
    forget(LIBRARY_PREFIX)


@st.cache_resource
def _login_store() -> LoginStore:
    """Return the logins shared by every session of this server.

    Returns:
        The login store.
    """
    return LoginStore()


def _render_login_link(settings: OAuthSettings) -> None:
    """Show the link that starts a Jamendo login, with a signed state for this attempt.

    Args:
        settings: Credentials of the Jamendo application.
    """
    state = oauth.new_state(settings.client_secret, time.time())
    render_login_link(oauth.authorize_url(settings, state))
    st.sidebar.caption(_LOGIN_CAPTION)


def _render_account_box(account: Account) -> bool:
    """Show who is logged in and a log-out button.

    Args:
        account: The logged-in user.

    Returns:
        True when the user pressed the log-out button.
    """
    if is_jamendo_url(account.user.image_url):
        st.sidebar.image(account.user.image_url, width=_AVATAR_WIDTH)
    st.sidebar.text(f"Logged in as {account.user.label}")
    return st.sidebar.button("Log out", key="jamendo-logout")
