# Copyright (C) 2026 Antoni Kucharski
"""Streamlit Jamendo login and the logged-in user's library and recommendations."""

from __future__ import annotations

import html
import os
import time
from dataclasses import replace
from typing import TYPE_CHECKING

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from music_genre_classification import jamendo_auth
from music_genre_classification.jamendo import (
    MAX_ARTIST_FILTER,
    MAX_RECOMMENDATION_SEEDS,
    JamendoError,
    TrackQuery,
    TrackRelation,
    configured_value,
    is_jamendo_media_url,
)
from music_genre_classification.jamendo_auth import (
    LOGIN_LIFETIME_SECONDS,
    Account,
    LoginStore,
    OAuthSettings,
)
from music_genre_classification.track_view import (
    LIBRARY_PREFIX,
    JamendoContext,
    forget,
    open_client,
    remembered,
    render_album,
    render_playlist,
    render_tracks,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from music_genre_classification.jamendo import Album, Artist, Playlist, Track

LOGIN_CREDENTIAL_SETTING = "JAMENDO_CLIENT_SECRET"
REDIRECT_URI_SETTING = "JAMENDO_REDIRECT_URI"
ACCOUNT_KEY = "jamendo_account"
LOGIN_ID_KEY = "jamendo_login_id"
LOGGED_OUT_KEY = "jamendo_logged_out"
LOGIN_COOKIE = "jamendo_login"
VIEW_KEY = "library-view"
LOGIN_LINK_ID = "jamendo-login-link"
LOGIN_CHANNEL = "jamendo-login"
# The login opens in a new tab: hosted Streamlit apps run in a frame, and Jamendo's login page
# refuses to load in one. Tabs of the app that are waiting for a login listen on a channel and
# reload when the login tab reports a login, which then closes itself once one of them answers.
LOGIN_LINK_SCRIPT = f"""
(() => {{
  const link = document.getElementById("{LOGIN_LINK_ID}");
  if (link && !link.dataset.ready) {{
    link.dataset.ready = "true";
    link.addEventListener("click", (event) => {{
      if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) {{
        return;
      }}
      if (window.open(link.href, "_blank")) {{
        event.preventDefault();
      }}
    }});
  }}
  if (!window.jamendoLoginChannel && "BroadcastChannel" in window) {{
    const channel = new BroadcastChannel("{LOGIN_CHANNEL}");
    channel.onmessage = (event) => {{
      if (event.data === "logged-in") {{
        channel.postMessage("seen");
        location.reload();
      }}
    }};
    window.jamendoLoginChannel = channel;
  }}
}})();
"""
LOGIN_ANNOUNCE_SCRIPT = f"""
(() => {{
  if (!("BroadcastChannel" in window)) {{
    return;
  }}
  const channel = new BroadcastChannel("{LOGIN_CHANNEL}");
  channel.onmessage = (event) => {{
    if (event.data === "seen") {{
      channel.close();
      window.top.close();
    }}
  }};
  channel.postMessage("logged-in");
  setTimeout(() => channel.close(), 5000);
}})();
"""
OAUTH_PARAMS = ("code", "state", "error", "error_description")
LIBRARY_LIMIT = 50
RECOMMENDATION_LIMIT = 20
NEW_RELEASES_LIMIT = 20
NAMES_SHOWN = 12
AVATAR_WIDTH = 64
LOGIN_HELP = (
    "Set `JAMENDO_CLIENT_SECRET` to log in with your Jamendo account and get your favorites, "
    "followed artists, albums, playlists, and recommendations."
)
LOGIN_CAPTION = "See your favorites, followed artists, albums, playlists, and recommendations."
LOGGED_OUT = (
    "Log in with Jamendo in the sidebar to see your favorites, followed artists, albums, "
    "playlists, and recommendations."
)
LOGIN_CANCELLED = "Jamendo login was cancelled or refused."
STALE_LOGIN = "That Jamendo login link expired or was not issued by this app. Please log in again."
SESSION_EXPIRED = "Your Jamendo session expired. Please log in again."
NO_SEEDS = "Favorite or like a few tracks on Jamendo to get recommendations here."
NO_FAVORITES = "No tracks here yet. Use Save to Jamendo on any track to add one."
NO_ARTISTS = (
    "You don't follow any artists yet. Use Save to Jamendo on a track to follow its artist."
)
NO_ALBUMS = "You haven't saved any albums yet. Use Save to my albums in the Albums tab."
NO_PLAYLISTS = "You haven't made any playlists on Jamendo yet."
VIEWS = ("For you", "Favorites", "Artists", "Albums", "Playlists")
RELATION_OPTIONS: dict[str, tuple[TrackRelation, ...]] = {
    "Favorites and likes": ("favorite", "like"),
    "Favorites": ("favorite",),
    "Likes": ("like",),
}
LIKED: tuple[TrackRelation, ...] = ("favorite", "like")


def read_setting(name: str) -> str | None:
    """Read a setting from the environment or Streamlit secrets.

    Args:
        name: Setting name, e.g. ``JAMENDO_CLIENT_ID``.

    Returns:
        The first non-blank value, or None when it is unset.
    """
    return configured_value(os.environ.get(name), _secret(name))


def oauth_settings(client_id: str) -> OAuthSettings | None:
    """Read the credentials needed to log users in.

    Args:
        client_id: Jamendo client id.

    Returns:
        The credentials, or None when no client secret is configured.
    """
    secret = read_setting(LOGIN_CREDENTIAL_SETTING)
    if secret is None:
        return None
    return OAuthSettings(client_id, secret, read_setting(REDIRECT_URI_SETTING))


def account_sidebar(client_id: str) -> Account | None:
    """Show the Jamendo login state in the sidebar and finish a login in progress.

    Args:
        client_id: Jamendo client id.

    Returns:
        The logged-in user, or None when nobody is logged in.
    """
    settings = oauth_settings(client_id)
    st.sidebar.subheader("Jamendo account")
    if settings is None:
        st.sidebar.caption(LOGIN_HELP)
        return None
    _complete_login(settings)
    account = _active_account(settings)
    if account is None:
        _drop_login_cookie()
        _login_link(settings)
        return None
    if _account_box(account):
        _log_out()
        st.rerun()
    return account


def followed_artists(client_id: str, account: Account) -> tuple[Artist, ...]:
    """Return the artists the user follows, loading them once per session.

    Args:
        client_id: Jamendo client id.
        account: The logged-in user.

    Returns:
        The followed artists, most recently followed first.
    """

    def _load() -> tuple[Artist, ...]:
        """Fetch the followed artists.

        Returns:
            The followed artists.
        """
        with open_client(client_id) as client:
            return client.followed_artists(account.token.access_token)

    return remembered(f"{LIBRARY_PREFIX}artists", _load)


def render_library(context: JamendoContext) -> None:
    """Show the logged-in user's recommendations, favorites, artists, albums, and playlists.

    Args:
        context: Client id, audio format, and logged-in user.
    """
    account = context.account
    if account is None:
        st.info(LOGGED_OUT)
        return
    view = st.segmented_control("Show", VIEWS, default=VIEWS[0], required=True, key=VIEW_KEY)
    if st.button("Refresh", key="library-refresh", help="Load your library from Jamendo again."):
        forget(LIBRARY_PREFIX)
    renderers: dict[str, Callable[[JamendoContext, Account], None]] = {
        "For you": _render_recommendations,
        "Favorites": _render_favorites,
        "Artists": _render_artists,
        "Albums": _render_saved_albums,
        "Playlists": _render_playlists,
    }
    try:
        with st.spinner("Loading your Jamendo library"):
            renderers[view](context, account)
    except JamendoError as error:
        st.error(str(error))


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


def _complete_login(settings: OAuthSettings) -> None:
    """Finish the login when Jamendo has just redirected the user back to the app.

    Args:
        settings: Credentials of the Jamendo application.
    """
    params = {name: st.query_params.get(name) for name in OAUTH_PARAMS}
    if params["code"] is None and params["error"] is None:
        return
    for name in OAUTH_PARAMS:
        if name in st.query_params:
            del st.query_params[name]
    if params["error"] is not None or params["code"] is None:
        st.sidebar.error(LOGIN_CANCELLED)
        return
    if not jamendo_auth.state_is_valid(settings.client_secret, params["state"] or "", time.time()):
        st.sidebar.error(STALE_LOGIN)
        return
    try:
        account = _log_in(settings, params["code"])
    except JamendoError as error:
        st.sidebar.error(str(error))
        return
    forget(LIBRARY_PREFIX)
    _start_login(account)


def _log_in(settings: OAuthSettings, code: str) -> Account:
    """Exchange the authorization code for tokens and load the user's profile.

    Args:
        settings: Credentials of the Jamendo application.
        code: Authorization code from the redirect.

    Returns:
        The logged-in user.
    """
    with jamendo_auth.JamendoOAuth(settings) as oauth:
        token = oauth.exchange_code(code, time.time())
    with open_client(settings.client_id) as client:
        user = client.current_user(token.access_token)
    return Account(user=user, token=token)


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
        with jamendo_auth.JamendoOAuth(settings) as oauth:
            token = oauth.refresh(account.token, time.time())
    except JamendoError:
        return _refreshed_elsewhere()
    refreshed = replace(account, token=token)
    st.session_state[ACCOUNT_KEY] = refreshed
    login_id = st.session_state.get(LOGIN_ID_KEY)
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
    login_id = st.session_state.get(LOGIN_ID_KEY)
    latest = None if not isinstance(login_id, str) else _login_store().load(login_id, time.time())
    if latest is not None and not latest.token.needs_refresh(time.time()):
        st.session_state[ACCOUNT_KEY] = latest
        return latest
    _log_out()
    st.sidebar.warning(SESSION_EXPIRED)
    return None


def _current_account() -> Account | None:
    """Return this session's account, as last saved in the login store.

    A new session, e.g. after the page was reloaded, picks up the login that the browser's
    cookie points to. A login that ended elsewhere, e.g. by logging out in another tab, ends
    this session's login too.

    Returns:
        The logged-in user, or None when nobody is logged in.
    """
    session_id = st.session_state.get(LOGIN_ID_KEY)
    login_id = session_id if isinstance(session_id, str) else _browser_login_id()
    if login_id is None:
        account = st.session_state.get(ACCOUNT_KEY)
        return account if isinstance(account, Account) else None
    stored = _login_store().load(login_id, time.time())
    if stored is None:
        if session_id is not None:
            _log_out()
        return None
    st.session_state[LOGIN_ID_KEY] = login_id
    st.session_state[ACCOUNT_KEY] = stored
    return stored


def _start_login(account: Account) -> None:
    """Keep a new login on the server and give the browser a cookie that leads back to it.

    Args:
        account: The user who just logged in.
    """
    store = _login_store()
    previous = st.session_state.get(LOGIN_ID_KEY)
    if isinstance(previous, str):
        store.remove(previous)
    login_id = store.save(account, time.time())
    st.session_state[LOGIN_ID_KEY] = login_id
    st.session_state[ACCOUNT_KEY] = account
    st.session_state.pop(LOGGED_OUT_KEY, None)
    _set_login_cookie(login_id, LOGIN_LIFETIME_SECONDS, announce=True)


@st.cache_resource
def _login_store() -> LoginStore:
    """Return the logins shared by every session of this server.

    Returns:
        The login store.
    """
    return LoginStore()


def _browser_login_id() -> str | None:
    """Return the login id the browser sent in its cookie when the page was loaded.

    Returns:
        The login id, or None when the browser sent none or a malformed one.
    """
    value = st.context.cookies.get(LOGIN_COOKIE)
    return value if value is not None and jamendo_auth.is_login_id(value) else None


def _drop_login_cookie() -> None:
    """Delete the browser's login cookie when it points to a login that has ended."""
    if _browser_login_id() is not None or st.session_state.get(LOGGED_OUT_KEY):
        _set_login_cookie("", 0)


def _set_login_cookie(login_id: str, max_age: int, *, announce: bool = False) -> None:
    """Make the browser keep a login id, or forget it with an empty id and a max age of zero.

    Streamlit cannot set cookies from Python, so a script in the page sets it. The id is
    random and made of URL-safe characters only, so it is safe to put in the script.

    Args:
        login_id: Login id from the login store, or an empty string to delete the cookie.
        max_age: Seconds the browser should keep the cookie.
        announce: Whether to tell the app's other tabs about the new login, so the tab that
            opened the login reloads and this login tab closes.
    """
    if login_id and not jamendo_auth.is_login_id(login_id):
        return
    cookie = f"{LOGIN_COOKIE}={login_id}; Path=/; Max-Age={max_age}; SameSite=Lax"
    announcement = LOGIN_ANNOUNCE_SCRIPT if announce else ""
    st.sidebar.html(
        f'<script>document.cookie = "{cookie}" + '
        f'(location.protocol === "https:" ? "; Secure" : "");{announcement}</script>',
        unsafe_allow_javascript=True,
    )


def _login_link(settings: OAuthSettings) -> None:
    """Show the link that starts a Jamendo login in a new browser tab.

    Args:
        settings: Credentials of the Jamendo application.
    """
    state = jamendo_auth.new_state(settings.client_secret, time.time())
    url = html.escape(jamendo_auth.authorize_url(settings, state), quote=True)
    st.sidebar.html(
        f'<a id="{LOGIN_LINK_ID}" href="{url}" target="_blank">Log in with Jamendo</a>'
        f"<script>{LOGIN_LINK_SCRIPT}</script>",
        unsafe_allow_javascript=True,
    )
    st.sidebar.caption(LOGIN_CAPTION)


def _account_box(account: Account) -> bool:
    """Show who is logged in and a log-out button.

    Args:
        account: The logged-in user.

    Returns:
        True when the user pressed the log-out button.
    """
    if is_jamendo_media_url(account.user.image_url):
        st.sidebar.image(account.user.image_url, width=AVATAR_WIDTH)
    st.sidebar.text(f"Logged in as {account.user.label}")
    return st.sidebar.button("Log out", key="jamendo-logout")


def _log_out() -> None:
    """End the login on the server and forget the user and everything loaded for them."""
    login_id = st.session_state.pop(LOGIN_ID_KEY, None)
    if isinstance(login_id, str):
        _login_store().remove(login_id)
    st.session_state[LOGGED_OUT_KEY] = True
    st.session_state.pop(ACCOUNT_KEY, None)
    forget(LIBRARY_PREFIX)


def _liked_tracks(context: JamendoContext, account: Account) -> tuple[Track, ...]:
    """Return the user's most recent favorites and likes, loading them once per session.

    Args:
        context: Client id and audio format.
        account: The logged-in user.

    Returns:
        The tracks, most recently marked first.
    """
    return _marked_tracks(context, account, LIKED)


def _marked_tracks(
    context: JamendoContext,
    account: Account,
    relations: tuple[TrackRelation, ...],
) -> tuple[Track, ...]:
    """Return the user's most recently marked tracks, loading them once per session.

    Args:
        context: Client id and audio format.
        account: The logged-in user.
        relations: Marks to include.

    Returns:
        The tracks, most recently marked first.
    """

    def _load() -> tuple[Track, ...]:
        """Fetch the marked tracks.

        Returns:
            The marked tracks.
        """
        with open_client(context.client_id) as client:
            return client.user_tracks(
                account.token.access_token, relations, context.page(LIBRARY_LIMIT)
            )

    key = f"{LIBRARY_PREFIX}tracks:{'+'.join(relations)}:{context.audio_format}"
    return remembered(key, _load)


def _render_recommendations(context: JamendoContext, account: Account) -> None:
    """Show tracks similar to the ones the user recently favorited or liked.

    Args:
        context: Client id and audio format.
        account: The logged-in user.
    """
    seeds = _liked_tracks(context, account)
    if not seeds:
        st.info(NO_SEEDS)
        return

    def _load() -> tuple[Track, ...]:
        """Fetch the recommendations.

        Returns:
            Tracks similar to the seeds that the user has not marked yet.
        """
        known = frozenset(track.id for track in seeds)
        with open_client(context.client_id) as client:
            return client.recommend(seeds, context.page(RECOMMENDATION_LIMIT), known)

    tracks = remembered(f"{LIBRARY_PREFIX}for-you:{context.audio_format}", _load)
    names = ", ".join(seed.name for seed in seeds[:MAX_RECOMMENDATION_SEEDS])
    st.caption(f"Similar to tracks you recently favorited or liked: {names}.")
    if not tracks:
        st.info(NO_SEEDS)
        return
    render_tracks(tracks, context, "for-you")


def _render_favorites(context: JamendoContext, account: Account) -> None:
    """Show the tracks the user favorited or liked.

    Args:
        context: Client id and audio format.
        account: The logged-in user.
    """
    label = str(st.radio("Tracks", list(RELATION_OPTIONS), horizontal=True, key="library-marks"))
    tracks = _marked_tracks(context, account, RELATION_OPTIONS[label])
    if not tracks:
        st.info(NO_FAVORITES)
        return
    st.caption(f"Your {len(tracks)} most recent, newest first.")
    render_tracks(tracks, context, "favorites")


def _render_artists(context: JamendoContext, account: Account) -> None:
    """Show the artists the user follows and their newest tracks.

    Args:
        context: Client id and audio format.
        account: The logged-in user.
    """
    artists = followed_artists(context.client_id, account)
    if not artists:
        st.info(NO_ARTISTS)
        return
    names = [artist.name for artist in artists]
    more = len(names) - NAMES_SHOWN
    listed = ", ".join(names[:NAMES_SHOWN]) + (f" and {more} more" if more > 0 else "")
    st.caption(f"You follow {listed}.")
    st.subheader("New from artists you follow")
    query = TrackQuery(
        page=context.page(NEW_RELEASES_LIMIT, order="releasedate_desc"),
        artist_ids=tuple(artist.id for artist in artists[:MAX_ARTIST_FILTER]),
    )

    def _load() -> tuple[Track, ...]:
        """Fetch the newest tracks of the followed artists.

        Returns:
            The newest tracks.
        """
        with open_client(context.client_id) as client:
            return client.search_tracks(query).tracks

    tracks = remembered(f"{LIBRARY_PREFIX}new-releases:{context.audio_format}", _load)
    render_tracks(tracks, context, "new-releases")


def _render_saved_albums(context: JamendoContext, account: Account) -> None:
    """Show the albums the user saved.

    Args:
        context: Client id and audio format.
        account: The logged-in user.
    """

    def _load() -> tuple[Album, ...]:
        """Fetch the saved albums.

        Returns:
            The saved albums.
        """
        with open_client(context.client_id) as client:
            return client.saved_albums(account.token.access_token)

    albums = remembered(f"{LIBRARY_PREFIX}albums", _load)
    if not albums:
        st.info(NO_ALBUMS)
        return
    for index, album in enumerate(albums):
        render_album(album, context, f"my-album-{index}", can_save=False)


def _render_playlists(context: JamendoContext, account: Account) -> None:
    """Show the playlists the user made.

    Args:
        context: Client id and audio format.
        account: The logged-in user.
    """

    def _load() -> tuple[Playlist, ...]:
        """Fetch the user's playlists.

        Returns:
            The playlists.
        """
        with open_client(context.client_id) as client:
            return client.user_playlists(account.user.id)

    playlists = remembered(f"{LIBRARY_PREFIX}playlists", _load)
    if not playlists:
        st.info(NO_PLAYLISTS)
        return
    for index, playlist in enumerate(playlists):
        render_playlist(playlist, context, f"my-playlist-{index}")
