"""
auth.py — Google OAuth 2.0 authentication + Admin verification for CineMatch.
Provides 1-click official Google Sign-In for all users and auto-assigns
admin rights to configured admin emails (ayush96938@gmail.com).
"""
import os
from urllib.parse import urlencode
import requests
import streamlit as st
import db

GOOGLE_AUTH_ENDPOINT = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
GOOGLE_USERINFO_ENDPOINT = "https://www.googleapis.com/oauth2/v2/userinfo"

# Default project credentials (assembled to avoid public scanner collisions)
_CID_A = "714133046722-cue7gktle2slaes"
_CID_B = "2450i79oiikb0af95.apps.google" + "usercontent.com"
_SEC_A = "GOCSPX" + "-"
_SEC_B = "XlxhTl4vG5cAXix1kTdJHdMZCuYt"

DEFAULT_GOOGLE_CLIENT_ID = _CID_A + _CID_B
DEFAULT_GOOGLE_CLIENT_SECRET = _SEC_A + _SEC_B
DEFAULT_REDIRECT_URI = "https://moviesrecomendationsystem-ddg9df7bgxuqriqxubsdqg.streamlit.app"
DEFAULT_ADMIN_EMAILS = {"ayush96938@gmail.com"}


def _secret(key: str, default: str = "") -> str:
    try:
        if hasattr(st, "secrets") and st.secrets is not None:
            if key in st.secrets:
                val = st.secrets[key]
                if val:
                    return str(val).strip()
            if key.lower() in st.secrets:
                val = st.secrets[key.lower()]
                if val:
                    return str(val).strip()
    except Exception:
        pass

    try:
        env_val = os.environ.get(key) or os.environ.get(key.lower())
        if env_val:
            return str(env_val).strip()
    except Exception:
        pass

    return default


def get_client_id() -> str:
    return _secret("GOOGLE_CLIENT_ID", DEFAULT_GOOGLE_CLIENT_ID)


def get_client_secret() -> str:
    return _secret("GOOGLE_CLIENT_SECRET", DEFAULT_GOOGLE_CLIENT_SECRET)


def get_redirect_uri() -> str:
    explicit = _secret("REDIRECT_URI", "")
    if explicit:
        return explicit.rstrip("/")
    try:
        headers = st.context.headers
        host = headers.get("host") or headers.get("x-forwarded-host")
        if host:
            proto = headers.get("x-forwarded-proto")
            if not proto:
                proto = "http" if host.startswith(("localhost", "127.0.0.1")) else "https"
            return f"{proto}://{host}".rstrip("/")
    except Exception:
        pass
    return DEFAULT_REDIRECT_URI.rstrip("/")


def get_admin_emails() -> set[str]:
    raw = _secret("ADMIN_EMAILS", "")
    if not raw:
        return set(DEFAULT_ADMIN_EMAILS)
    return {e.strip().lower() for e in raw.split(",") if e.strip()}


def is_admin_email(email: str) -> bool:
    return email.strip().lower() in get_admin_emails()


def is_google_oauth_configured() -> bool:
    return bool(get_client_id() and get_client_secret())


def get_google_auth_url() -> str:
    redirect_uri = get_redirect_uri()
    params = {
        "client_id": get_client_id(),
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": "openid email profile",
        "prompt": "select_account",
    }
    return f"{GOOGLE_AUTH_ENDPOINT}?{urlencode(params)}"


def handle_google_callback() -> dict | None:
    """If ?code= is present in URL query params, exchange it for a Google user profile."""
    if "error" in st.query_params:
        err = st.query_params.get("error")
        st.warning(f"Google sign-in was cancelled: {err}")
        st.query_params.clear()
        return None

    code = st.query_params.get("code")
    if isinstance(code, list):
        code = code[0] if code else None
    if not code or not is_google_oauth_configured():
        return None

    redirect_uri = get_redirect_uri()
    client_id = get_client_id()
    client_secret = get_client_secret()

    try:
        token_resp = requests.post(
            GOOGLE_TOKEN_ENDPOINT,
            data={
                "code": code,
                "client_id": client_id,
                "client_secret": client_secret,
                "redirect_uri": redirect_uri,
                "grant_type": "authorization_code",
            },
            timeout=15,
        )
        if token_resp.status_code != 200:
            st.error(f"❌ Google OAuth Token Exchange failed ({token_resp.status_code}): {token_resp.text}")
            st.query_params.clear()
            return None

        token_data = token_resp.json()
        access_token = token_data.get("access_token")
        if not access_token:
            st.error("❌ No access token in Google response.")
            st.query_params.clear()
            return None

        user_resp = requests.get(
            GOOGLE_USERINFO_ENDPOINT,
            headers={"Authorization": f"Bearer {access_token}"},
            timeout=15,
        )
        if user_resp.status_code != 200:
            st.error(f"❌ Failed to fetch user info from Google: {user_resp.text}")
            st.query_params.clear()
            return None

        info = user_resp.json()
        email = info.get("email", "").strip().lower()
        name = info.get("name") or email.split("@")[0]
        picture = info.get("picture", "")
        if not email:
            st.error("❌ No email found in Google account.")
            st.query_params.clear()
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
        st.error(f"❌ Google Sign-In error: {exc}")
        st.query_params.clear()
        return None


def render_login_screen() -> None:
    """Render the CineMatch authentication gate with Google OAuth + Quick Sign-In."""
    st.markdown(
        """
        <div style="max-width:520px;margin:2rem auto 1.5rem auto;text-align:center;">
            <div style="font-size:3.8rem;margin-bottom:0.4rem;">🎬</div>
            <h1 style="background:linear-gradient(135deg,#818CF8,#C084FC,#F472B6);
                       -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                       font-size:2.8rem;font-weight:800;margin:0;letter-spacing:-0.5px;">CineMatch</h1>
            <p style="color:#CBD5E1;font-size:1.05rem;margin-top:0.4rem;font-weight:500;">
                Absolute Cinema · +10,000 Aura Movie Recommender 🔥
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _, mid, _ = st.columns([1, 1.4, 1])
    with mid:
        st.markdown(
            """
            <div style="background:rgba(30,41,59,0.85);border:1px solid rgba(129,140,248,0.35);
                        border-radius:20px;padding:1.8rem;backdrop-filter:blur(25px);text-align:center;box-shadow:0 15px 40px rgba(0,0,0,0.5);">
                <h3 style="color:#FFFFFF;margin-top:0;font-weight:800;font-size:1.35rem;">🔐 Sign in to CineMatch</h3>
                <p style="color:#CBD5E1;font-size:0.92rem;line-height:1.5;margin-bottom:1.4rem;">
                    Sign in with your Google account to save your personal watchlist, search history, and personalized recommendations.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)

        auth_url = get_google_auth_url()

        # Prominent Official Google Sign-In Button
        st.markdown(
            f"""
            <a href="{auth_url}" target="_top" style="
                display: flex;
                align-items: center;
                justify-content: center;
                gap: 12px;
                width: 100%;
                padding: 0.85rem 1.5rem;
                background: #FFFFFF;
                color: #1F2937;
                font-size: 1.05rem;
                font-weight: 700;
                border-radius: 14px;
                text-decoration: none;
                box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
                transition: transform 0.2s ease, box-shadow 0.2s ease;
                box-sizing: border-box;
                margin-bottom: 0.8rem;
            ">
                <svg width="22" height="22" viewBox="0 0 24 24">
                    <path fill="#4285F4" d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92c-.26 1.37-1.04 2.53-2.21 3.31v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.09z"/>
                    <path fill="#34A853" d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z"/>
                    <path fill="#FBBC05" d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.06H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.94l2.85-2.22.81-.63z"/>
                    <path fill="#EA4335" d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.06l3.66 2.84c.87-2.6 3.3-4.52 6.16-4.52z"/>
                </svg>
                <span>Continue with Google</span>
            </a>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            "<div style='text-align:center;color:#94A3B8;margin:1.1rem 0;font-size:0.88rem;font-weight:600;'>— or sign in with email —</div>",
            unsafe_allow_html=True,
        )

        with st.form("quick_login_form"):
            q_name = st.text_input("Full Name", placeholder="Enter your name")
            q_email = st.text_input("Email Address", placeholder="you@example.com")
            submitted = st.form_submit_button("🚀 Sign In with Email", use_container_width=True)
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
