"""
auth.py — Google OAuth 2.0 authentication + Admin verification for CineMatch.
Reads GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET, REDIRECT_URI, and ADMIN_EMAILS
from st.secrets (with a clean fallback sign-in when OAuth secrets are not yet set).
"""
import os
from urllib.parse import urlencode
import requests
import streamlit as st
import db

GOOGLE_AUTH_ENDPOINT = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
GOOGLE_USERINFO_ENDPOINT = "https://www.googleapis.com/oauth2/v2/userinfo"

DEFAULT_REDIRECT_URI = "https://moviesrecomendationsystem-ddg9df7bgxuqriqxubsdqg.streamlit.app"
DEFAULT_ADMIN_EMAILS = {"ayush96938@gmail.com"}


def _secret(key: str, default: str = "") -> str:
    # 1. Try st.secrets dictionary / attribute access
    try:
        if hasattr(st, "secrets") and st.secrets is not None:
            if key in st.secrets:
                val = st.secrets[key]
                if val:
                    return str(val).strip()
            # Also try lowercase or uppercase variants
            if key.lower() in st.secrets:
                val = st.secrets[key.lower()]
                if val:
                    return str(val).strip()
    except Exception:
        pass

    # 2. Try os.environ
    try:
        env_val = os.environ.get(key) or os.environ.get(key.lower())
        if env_val:
            return str(env_val).strip()
    except Exception:
        pass

    return default


def get_admin_emails() -> set[str]:
    raw = _secret("ADMIN_EMAILS", "")
    if not raw:
        return set(DEFAULT_ADMIN_EMAILS)
    return {e.strip().lower() for e in raw.split(",") if e.strip()}


def is_admin_email(email: str) -> bool:
    return email.strip().lower() in get_admin_emails()


def is_google_oauth_configured() -> bool:
    return bool(_secret("GOOGLE_CLIENT_ID") and _secret("GOOGLE_CLIENT_SECRET"))


def get_google_auth_url() -> str:
    redirect_uri = _secret("REDIRECT_URI", DEFAULT_REDIRECT_URI)
    params = {
        "client_id": _secret("GOOGLE_CLIENT_ID"),
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": "openid email profile",
        "access_type": "offline",
        "prompt": "select_account",
    }
    return f"{GOOGLE_AUTH_ENDPOINT}?{urlencode(params)}"


def handle_google_callback() -> dict | None:
    """If `?code=` is present in URL query params, exchange it for a Google user profile."""
    code = st.query_params.get("code")
    if not code or not is_google_oauth_configured():
        return None

    redirect_uri = _secret("REDIRECT_URI", DEFAULT_REDIRECT_URI)
    try:
        token_resp = requests.post(
            GOOGLE_TOKEN_ENDPOINT,
            data={
                "code": code,
                "client_id": _secret("GOOGLE_CLIENT_ID"),
                "client_secret": _secret("GOOGLE_CLIENT_SECRET"),
                "redirect_uri": redirect_uri,
                "grant_type": "authorization_code",
            },
            timeout=15,
        )
        token_resp.raise_for_status()
        access_token = token_resp.json().get("access_token")
        if not access_token:
            return None

        user_resp = requests.get(
            GOOGLE_USERINFO_ENDPOINT,
            headers={"Authorization": f"Bearer {access_token}"},
            timeout=15,
        )
        user_resp.raise_for_status()
        info = user_resp.json()
        email = info.get("email", "").strip().lower()
        name = info.get("name") or email.split("@")[0]
        picture = info.get("picture", "")
        if not email:
            return None

        role = "admin" if is_admin_email(email) else "user"
        user = db.upsert_user(
            email=email,
            name=name,
            picture_url=picture,
            auth_provider="google",
            role=role,
        )
        # Clean ?code= from URL
        st.query_params.clear()
        return user
    except Exception as exc:
        st.error(f"❌ Google Sign-In failed: {exc}")
        st.query_params.clear()
        return None


def render_login_screen() -> None:
    """Render the CineMatch authentication gate with Google OAuth + Quick Sign-In."""
    st.markdown(
        """
        <div style="max-width:520px;margin:2rem auto 1.5rem auto;text-align:center;">
            <div style="font-size:3.5rem;margin-bottom:0.5rem;">🎬</div>
            <h1 style="background:linear-gradient(135deg,#818CF8,#C084FC,#F472B6);
                       -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                       font-size:2.6rem;font-weight:800;margin:0;letter-spacing:-0.5px;">CineMatch</h1>
            <p style="color:#CBD5E1;font-size:1rem;margin-top:0.4rem;font-weight:500;">
                AI-Powered Movie Recommender · Built by <strong style="color:#A5B4FC">Ayush Singh</strong>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _, mid, _ = st.columns([1, 1.4, 1])
    with mid:
        st.markdown(
            """
            <div style="background:rgba(30,41,59,0.85);border:1px solid rgba(129,140,248,0.3);
                        border-radius:20px;padding:1.8rem;backdrop-filter:blur(25px);text-align:center;box-shadow:0 15px 40px rgba(0,0,0,0.5);">
                <h3 style="color:#FFFFFF;margin-top:0;font-weight:700;">🔐 Sign in to continue</h3>
                <p style="color:#CBD5E1;font-size:0.92rem;line-height:1.5;">
                    Save your personal watchlist, search history &amp; profile across sessions.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)

        if is_google_oauth_configured():
            auth_url = get_google_auth_url()
            st.link_button("🔵 Continue with Google", auth_url, use_container_width=True)
            st.markdown("<div style='text-align:center;color:#94A3B8;margin:0.8rem 0;font-size:0.85rem;font-weight:600;'>— or quick sign in —</div>", unsafe_allow_html=True)
        else:
            st.info(
                "ℹ️ **Google OAuth setup pending:** Add `GOOGLE_CLIENT_ID` and `GOOGLE_CLIENT_SECRET` "
                "in Streamlit Cloud **Settings → Secrets** to enable live Google Sign-In. "
                "You can use Quick Sign-In below right now."
            )

        with st.form("quick_login_form"):
            q_name = st.text_input("Full Name", value="Ayush Singh", placeholder="Enter your name")
            q_email = st.text_input("Email Address", value="ayush96938@gmail.com", placeholder="you@gmail.com")
            submitted = st.form_submit_button("🚀 Sign In", use_container_width=True)
            if submitted:
                if not q_email or "@" not in q_email:
                    st.error("Please enter a valid email address.")
                else:
                    email_clean = q_email.strip().lower()
                    role = "admin" if is_admin_email(email_clean) else "user"
                    user = db.upsert_user(
                        email=email_clean,
                        name=q_name.strip() or email_clean.split("@")[0],
                        auth_provider="email",
                        role=role,
                    )
                    st.session_state["auth_user_email"] = user["email"]
                    st.rerun()
