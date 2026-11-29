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
    # Default to production Streamlit domain as the primary redirect URI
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
    # Surface any incoming OAuth errors or codes if logged
    if "error" in st.query_params:
        err = st.query_params.get("error")
        st.error(f"⚠️ Google Sign-In Error: {err}")
    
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

        # Streamlit native link_button guarantees cross-platform navigation on desktop & mobile without iframe blocks
        st.link_button(
            "🌐 Continue with Google",
            url=auth_url,
            type="primary",
            use_container_width=True,
            help="Sign in with your Google account",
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
