# Copyright (C) 2026 Antoni Kucharski
"""The browser side of a Jamendo login: the login cookie, the login link, and tab messages.

The browser only ever holds a random login id (see ``jamendo.accounts``), in a cookie. Streamlit
can neither set cookies from Python nor open tabs, so small scripts in the page do both.
"""

from __future__ import annotations

import html
from collections.abc import Mapping
from typing import TYPE_CHECKING

import streamlit as st

from music_genre_classification.jamendo.accounts import LOGIN_LIFETIME_SECONDS, is_login_id

if TYPE_CHECKING:
    from streamlit.components.v2.types import ComponentRenderer

_LOGIN_COOKIE = "jamendo_login"
_LOGIN_LINK_ID = "jamendo-login-link"
_LOGIN_CHANNEL = "jamendo-login"
# The login opens in a new tab: hosted Streamlit apps run in a frame, and Jamendo's login page
# refuses to load in one. Tabs of the app that are waiting for a login listen on a channel and
# reload when the login tab reports a login, which then closes itself once one of them answers.
_LOGIN_LINK_SCRIPT = f"""
(() => {{
  const link = document.getElementById("{_LOGIN_LINK_ID}");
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
    const channel = new BroadcastChannel("{_LOGIN_CHANNEL}");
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
_LOGIN_ANNOUNCE_SCRIPT = f"""
(() => {{
  if (!("BroadcastChannel" in window)) {{
    return;
  }}
  const channel = new BroadcastChannel("{_LOGIN_CHANNEL}");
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
# Hosting proxies may not pass the browser's cookies on to the app, so a script in the page
# also reads the login cookie and hands it to the app, which then reruns with it.
_COOKIE_READER_KEY = "jamendo-login-cookie"
_COOKIE_READER_SCRIPT = f"""
export default function (component) {{
  if (component.data && component.data.known) {{
    return;
  }}
  const found = document.cookie.match(/(?:^|; ){_LOGIN_COOKIE}=([^;]*)/);
  if (found && found[1]) {{
    component.setStateValue("login_id", found[1]);
  }}
}}
"""


def read_page_cookie() -> None:
    """Let the page report its login cookie when the browser's request did not carry it."""
    with st.sidebar:
        _cookie_reader()(
            key=_COOKIE_READER_KEY,
            data={"known": _sent_login_id() is not None},
            on_login_id_change=_ignore,
        )


def browser_login_id() -> str | None:
    """Return the login id in the browser's cookie.

    Returns:
        The login id, or None when the browser has none or a malformed one.
    """
    value = _sent_login_id()
    reported = st.session_state.get(_COOKIE_READER_KEY)
    if value is None and isinstance(reported, Mapping):
        value = reported.get("login_id")
    return value if isinstance(value, str) and is_login_id(value) else None


def save_login_cookie(login_id: str) -> None:
    """Make the browser keep a new login, and tell the app's other tabs about it.

    The tab that opened the login then reloads, and this login tab closes.

    Args:
        login_id: Login id from the login store.
    """
    if is_login_id(login_id):  # it goes into a script, so only URL-safe characters may pass
        _write_cookie(login_id, LOGIN_LIFETIME_SECONDS, _LOGIN_ANNOUNCE_SCRIPT)


def delete_login_cookie() -> None:
    """Make the browser forget its login id."""
    _write_cookie("", 0)


def render_login_link(url: str) -> None:
    """Show the link that opens a Jamendo login page in a new browser tab.

    Args:
        url: Jamendo authorization URL.
    """
    href = html.escape(url, quote=True)
    st.sidebar.html(
        f'<a id="{_LOGIN_LINK_ID}" href="{href}" target="_blank">Log in with Jamendo</a>'
        f"<script>{_LOGIN_LINK_SCRIPT}</script>",
        unsafe_allow_javascript=True,
    )


def _write_cookie(value: str, max_age: int, extra_script: str = "") -> None:
    """Set the login cookie from a script in the page.

    Args:
        value: Cookie value, made of URL-safe characters only.
        max_age: Seconds the browser should keep the cookie; zero deletes it.
        extra_script: Script to run after setting the cookie.
    """
    cookie = f"{_LOGIN_COOKIE}={value}; Path=/; Max-Age={max_age}; SameSite=Lax"
    st.sidebar.html(
        f'<script>document.cookie = "{cookie}" + '
        f'(location.protocol === "https:" ? "; Secure" : "");{extra_script}</script>',
        unsafe_allow_javascript=True,
    )


@st.cache_resource
def _cookie_reader() -> ComponentRenderer:
    """Register the page script that reads the login cookie, once per server.

    Returns:
        The component's mounting command.
    """
    return st.components.v2.component("jamendo_login_cookie", js=_COOKIE_READER_SCRIPT)


def _ignore() -> None:
    """Do nothing; Streamlit needs a callback for every value a component reports."""


def _sent_login_id() -> str | None:
    """Return the login cookie the browser sent when the page was loaded.

    Returns:
        The cookie's value, or None when the browser sent none.
    """
    return st.context.cookies.get(_LOGIN_COOKIE)
