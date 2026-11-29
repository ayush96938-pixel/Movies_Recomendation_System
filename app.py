# =============================================================================
# 🎬 CineMatch — AI Movie Recommender
# =============================================================================
import streamlit as st
import requests
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from datetime import datetime
import time

import db
import auth

# ── Config ────────────────────────────────────────────────────────────────────
TMDB_API_KEY = "8265bd1679663a7ea12ac168da84d2e8"
TMDB_BASE    = "https://api.themoviedb.org/3"
TOTAL_PAGES  = 20   # 400 popular movies

LANG_OPTIONS = {
    "Any": None, "English": "en", "Hindi": "hi", "Spanish": "es",
    "French": "fr", "Korean": "ko", "Japanese": "ja", "German": "de",
    "Italian": "it", "Chinese": "zh",
}
AVATAR_OPTIONS = ["🎭", "🎬", "🍿", "🎥", "🌟", "🦸", "🧙", "🤖", "👑", "🎯"]

# ── Gen Z Intuitive Genre Vibes & Mood Presets ────────────────────────────────
GENRE_VIBES = {
    "Action": "💥 Action · Pure Adrenaline",
    "Adventure": "🗺️ Adventure · Main Character Quest",
    "Animation": "🎨 Animation · Peak Art",
    "Comedy": "😂 Comedy · Zero Chill",
    "Crime": "🕵️ Crime · Sus Activity",
    "Documentary": "📽️ Documentary · Big Brain Facts",
    "Drama": "🎭 Drama · Emotional Damage",
    "Family": "🏡 Family · Wholesome Vibes",
    "Fantasy": "🧙 Fantasy · Delulu World",
    "History": "📜 History · Lore Drop",
    "Horror": "👻 Horror · No Sleep Tonight",
    "Music": "🎵 Music · Certified Banger",
    "Mystery": "🔍 Mystery · Plot Twist Incoming",
    "Romance": "💘 Romance · Delulu Hours",
    "Science Fiction": "🚀 Sci-Fi · Big Brain Hours",
    "TV Movie": "📺 TV Movie · Couch Potato",
    "Thriller": "🔪 Thriller · Edge of Seat",
    "War": "⚔️ War · Absolute Chaos",
    "Western": "🤠 Western · Yeehaw Energy",
}

MOOD_PRESETS = {
    "🔥 Main Character Energy": ["Action", "Adventure", "Science Fiction"],
    "😭 Emotional Damage": ["Drama", "Romance"],
    "😂 Brain Off, Vibes On": ["Comedy", "Animation", "Family"],
    "💀 Spooky Szn (No Sleep)": ["Horror", "Thriller", "Mystery"],
    "🧠 Big Brain Hours": ["Science Fiction", "Documentary", "History"],
}

def format_genre(g: str) -> str:
    return GENRE_VIBES.get(g, f"🎬 {g}")

# ── Page setup ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CineMatch · AI Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── High-Contrast, Modern Cinema Dark CSS ─────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
    color: #F8FAFC;
}

/* Deep Obsidian background with subtle vibrant ambient radial lighting */
.stApp {
    background: radial-gradient(circle at 50% 0%, #1e1b4b 0%, #0f172a 45%, #020617 100%) !important;
    min-height: 100vh;
}
.block-container { padding: 1.2rem 2rem 3rem 2rem !important; max-width: 1400px; }

#MainMenu, footer, header { visibility: hidden; }

/* ── Typography & Readability Fixes ── */
p, span, label, div {
    color: #E2E8F0;
}
h1, h2, h3, h4, h5, h6 {
    color: #FFFFFF !important;
    font-weight: 700 !important;
}

/* ── Site Header ── */
.site-header {
    background: linear-gradient(135deg, rgba(30, 41, 59, 0.85) 0%, rgba(15, 23, 42, 0.95) 100%);
    border: 1px solid rgba(129, 140, 248, 0.25);
    backdrop-filter: blur(25px);
    border-radius: 20px;
    padding: 1.3rem 2.2rem;
    margin-bottom: 1.2rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    box-shadow: 0 10px 35px rgba(0, 0, 0, 0.4);
}
.site-header h1 {
    background: linear-gradient(135deg, #818CF8 0%, #C084FC 50%, #F472B6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-size: 2.2rem;
    font-weight: 800;
    margin: 0;
    letter-spacing: -0.5px;
}
.site-header .subtitle { color: #CBD5E1; font-size: 0.95rem; margin-top: 0.25rem; font-weight: 500; }
.welcome-badge {
    background: rgba(99, 102, 241, 0.15);
    border: 1px solid rgba(129, 140, 248, 0.35);
    border-radius: 50px;
    padding: 0.5rem 1.3rem;
    color: #E0E7FF;
    font-weight: 600;
    font-size: 0.95rem;
    display: flex;
    align-items: center;
    gap: 0.6rem;
}
.admin-pill {
    background: linear-gradient(135deg, #F59E0B, #FBBF24);
    color: #0F172A;
    font-size: 0.72rem;
    font-weight: 800;
    padding: 3px 9px;
    border-radius: 20px;
    letter-spacing: 0.5px;
}

/* ── Navigation Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(15, 23, 42, 0.85);
    border-radius: 14px;
    padding: 6px;
    border: 1px solid rgba(148, 163, 184, 0.2);
    gap: 6px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 10px;
    color: #94A3B8 !important;
    font-weight: 600;
    font-size: 0.95rem;
    padding: 0.6rem 1.4rem;
    transition: all 0.25s ease;
}
.stTabs [data-baseweb="tab"]:hover {
    color: #FFFFFF !important;
    background: rgba(255, 255, 255, 0.05);
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%) !important;
    color: #FFFFFF !important;
    box-shadow: 0 4px 15px rgba(99, 102, 241, 0.4);
}
.stTabs [data-baseweb="tab-panel"] { padding-top: 1.5rem; }

/* ── Movie Cards with High Contrast & Hover Elevation ── */
.movie-card {
    background: rgba(30, 41, 59, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 16px;
    overflow: hidden;
    backdrop-filter: blur(12px);
    transition: transform 0.3s cubic-bezier(0.16, 1, 0.3, 1), box-shadow 0.3s ease, border-color 0.3s ease;
    width: 100%;
    margin-bottom: 0.4rem;
}
.movie-card:hover {
    transform: translateY(-6px);
    box-shadow: 0 16px 36px rgba(0, 0, 0, 0.5), 0 0 20px rgba(99, 102, 241, 0.25);
    border-color: rgba(129, 140, 248, 0.6);
}
.movie-card img {
    width: 100%;
    aspect-ratio: 2/3;
    object-fit: cover;
    display: block;
}
.card-body { padding: 0.9rem; }
.card-title {
    color: #FFFFFF !important;
    font-weight: 700;
    font-size: 0.95rem;
    margin-bottom: 0.35rem;
    line-height: 1.35;
    min-height: 2.7em;
    overflow: hidden;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
}
.card-meta { color: #CBD5E1; font-size: 0.8rem; margin-bottom: 0.5rem; font-weight: 500; }
.rating-chip {
    display: inline-block;
    background: linear-gradient(135deg, #F59E0B, #FBBF24);
    color: #0F172A;
    font-size: 0.72rem;
    font-weight: 800;
    padding: 2px 8px;
    border-radius: 20px;
}
.match-chip {
    display: inline-block;
    background: linear-gradient(135deg, #4F46E5, #7C3AED);
    color: #FFFFFF;
    font-size: 0.72rem;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 20px;
    margin-left: 4px;
}
.genre-chip {
    display: inline-block;
    background: rgba(99, 102, 241, 0.2);
    border: 1px solid rgba(129, 140, 248, 0.4);
    color: #C7D2FE;
    font-size: 0.68rem;
    font-weight: 600;
    padding: 2px 7px;
    border-radius: 20px;
    margin: 2px 2px 0 0;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    padding: 0.6rem 1.4rem !important;
    transition: all 0.25s ease !important;
    box-shadow: 0 4px 14px rgba(79, 70, 229, 0.35) !important;
    font-size: 0.92rem !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(99, 102, 241, 0.55) !important;
    background: linear-gradient(135deg, #4338CA 0%, #6D28D9 100%) !important;
}

/* Secondary Action Buttons (e.g., Inspect, Cancel) */
div[data-testid="column"] button[kind="secondary"] {
    background: rgba(30, 41, 59, 0.8) !important;
    border: 1px solid rgba(148, 163, 184, 0.3) !important;
    color: #E2E8F0 !important;
}

/* ── Form Inputs & Selectboxes ── */
.stSelectbox > div > div,
.stMultiSelect > div > div,
.stSlider > div {
    background: rgba(30, 41, 59, 0.9) !important;
    border: 1px solid rgba(148, 163, 184, 0.35) !important;
    border-radius: 12px !important;
    color: #FFFFFF !important;
}
.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
    background: rgba(30, 41, 59, 0.9) !important;
    border: 1px solid rgba(148, 163, 184, 0.35) !important;
    border-radius: 12px !important;
    color: #FFFFFF !important;
    font-size: 0.95rem;
}
.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
    border-color: #818CF8 !important;
    box-shadow: 0 0 0 2px rgba(129, 140, 248, 0.35) !important;
}
label, .stWidgetLabel p {
    color: #E2E8F0 !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
}

/* ── Section Headers ── */
.section-header {
    color: #FFFFFF !important;
    font-size: 1.4rem;
    font-weight: 800;
    margin: 1.6rem 0 1rem 0;
    display: flex;
    align-items: center;
    gap: 0.6rem;
    letter-spacing: -0.3px;
}
.section-header::after {
    content: '';
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, rgba(129, 140, 248, 0.4), transparent);
    margin-left: 0.8rem;
}

/* ── Stats Cards ── */
.stat-card {
    background: rgba(30, 41, 59, 0.7);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 16px;
    padding: 1.2rem;
    text-align: center;
    backdrop-filter: blur(15px);
}
.stat-number {
    font-size: 2.2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #818CF8 0%, #C084FC 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.stat-label { color: #CBD5E1; font-size: 0.85rem; font-weight: 600; margin-top: 0.3rem; }

/* ── Movie Inspector Modal Card ── */
.inspector-card {
    background: linear-gradient(135deg, rgba(30, 41, 59, 0.95) 0%, rgba(15, 23, 42, 0.98) 100%);
    border: 1px solid rgba(129, 140, 248, 0.4);
    border-radius: 20px;
    padding: 1.8rem;
    margin-bottom: 2rem;
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.6), 0 0 30px rgba(99, 102, 241, 0.2);
    backdrop-filter: blur(25px);
}
.inspector-title {
    font-size: 1.8rem;
    font-weight: 800;
    color: #FFFFFF;
    margin-bottom: 0.3rem;
    line-height: 1.25;
}
.inspector-tagline {
    font-style: italic;
    color: #C084FC;
    font-size: 1rem;
    margin-bottom: 1rem;
}
.inspector-overview {
    color: #E2E8F0;
    font-size: 1rem;
    line-height: 1.6;
    margin-bottom: 1.2rem;
}
.meta-badge {
    display: inline-block;
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(255, 255, 255, 0.15);
    color: #F1F5F9;
    font-size: 0.85rem;
    font-weight: 600;
    padding: 4px 12px;
    border-radius: 8px;
    margin-right: 6px;
    margin-bottom: 6px;
}

/* ── History Items ── */
.history-item {
    background: rgba(30, 41, 59, 0.7);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-left: 4px solid #6366F1;
    border-radius: 12px;
    padding: 1.1rem 1.3rem;
    margin-bottom: 0.9rem;
}
.history-time { color: #94A3B8; font-size: 0.8rem; margin-bottom: 0.3rem; font-weight: 500; }
.history-query { color: #FFFFFF; font-weight: 700; font-size: 1.05rem; }
.history-results { color: #CBD5E1; font-size: 0.88rem; margin-top: 0.35rem; }

/* ── Profile Card ── */
.profile-card {
    background: rgba(30, 41, 59, 0.75);
    border: 1px solid rgba(148, 163, 184, 0.25);
    border-radius: 20px;
    padding: 2.2rem;
    text-align: center;
    backdrop-filter: blur(20px);
}
.profile-avatar { font-size: 4.2rem; margin-bottom: 0.6rem; }
.profile-name { color: #FFFFFF; font-size: 1.6rem; font-weight: 800; }
.profile-username { color: #818CF8; font-size: 0.95rem; font-weight: 600; margin-bottom: 0.6rem; }
.profile-bio { color: #CBD5E1; font-size: 0.95rem; line-height: 1.5; }

/* ── Empty State ── */
.empty-state {
    text-align: center;
    padding: 4rem 2rem;
    background: rgba(30, 41, 59, 0.4);
    border-radius: 16px;
    border: 1px dashed rgba(148, 163, 184, 0.25);
}
.empty-state .icon { font-size: 3rem; margin-bottom: 0.8rem; }
.empty-state .msg { font-size: 1.15rem; color: #FFFFFF; font-weight: 600; }
.empty-state .hint { font-size: 0.92rem; color: #94A3B8; margin-top: 0.4rem; }

.filter-panel {
    background: rgba(30, 41, 59, 0.75);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 16px;
    padding: 1.3rem 1.6rem;
    margin-bottom: 1.5rem;
}

hr { border-color: rgba(148, 163, 184, 0.2) !important; margin: 1.5rem 0 !important; }
</style>
""", unsafe_allow_html=True)

# ── Initialize DB & Auth ──────────────────────────────────────────────────────
db.init_db()

if "auth_user_email" not in st.session_state:
    callback_user = auth.handle_google_callback()
    if callback_user:
        st.session_state["auth_user_email"] = callback_user["email"]

current_email = st.session_state.get("auth_user_email")
user = db.get_user(current_email) if current_email else None

if not user:
    auth.render_login_screen()
    st.stop()

# ── Data Pipeline ─────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def _genre_map():
    try:
        r = requests.get(f"{TMDB_BASE}/genre/movie/list",
                         params={"api_key": TMDB_API_KEY, "language": "en-US"}, timeout=10)
        return {g["id"]: g["name"] for g in r.json().get("genres", [])}
    except Exception:
        return {}


@st.cache_data(show_spinner=False)
def load_data():
    gmap = _genre_map()
    rows = []
    for page in range(1, TOTAL_PAGES + 1):
        try:
            r = requests.get(f"{TMDB_BASE}/movie/popular",
                             params={"api_key": TMDB_API_KEY, "language": "en-US", "page": page},
                             timeout=10)
            if r.status_code != 200:
                break
            for m in r.json().get("results", []):
                genre_names = [gmap.get(gid, "") for gid in m.get("genre_ids", [])]
                genres_tag  = " ".join(g.replace(" ", "") for g in genre_names)
                overview    = (m.get("overview") or "").replace("\n", " ")
                raw_date    = m.get("release_date") or "2000-01-01"
                year        = int(raw_date[:4]) if raw_date[:4].isdigit() else 2000
                rows.append({
                    "movie_id":    m["id"],
                    "title":       m.get("title", "Unknown"),
                    "tag":         f"{m.get('title','')} {genres_tag} {overview}".lower(),
                    "genres":      [g for g in genre_names if g],
                    "year":        year,
                    "rating":      round(float(m.get("vote_average", 0)), 1),
                    "vote_count":  m.get("vote_count", 0),
                    "language":    m.get("original_language", "en"),
                    "poster_path": m.get("poster_path", ""),
                    "backdrop_path": m.get("backdrop_path", ""),
                    "overview":    overview,
                    "popularity":  float(m.get("popularity", 0)),
                })
        except Exception:
            break

    if not rows:
        return pd.DataFrame(), np.array([]), {}, []

    df  = pd.DataFrame(rows).drop_duplicates(subset="movie_id").reset_index(drop=True)
    cv  = CountVectorizer(max_features=5000, stop_words="english")
    sim = cosine_similarity(cv.fit_transform(df["tag"]).toarray())

    all_genres = sorted({g for genres in df["genres"] for g in genres if g})
    return df, sim, gmap, all_genres


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_movie_extra_details(movie_id: int):
    """Fetch credits, runtime, tagline and full details from TMDb API."""
    try:
        url = f"{TMDB_BASE}/movie/{movie_id}?api_key={TMDB_API_KEY}&append_to_response=credits"
        r = requests.get(url, timeout=6)
        if r.status_code == 200:
            data = r.json()
            cast_list = [c["name"] for c in data.get("credits", {}).get("cast", [])[:5]]
            directors = [c["name"] for c in data.get("credits", {}).get("crew", []) if c.get("job") == "Director"]
            return {
                "tagline": data.get("tagline", ""),
                "runtime": data.get("runtime", 0),
                "cast": cast_list,
                "director": directors[0] if directors else "",
                "homepage": data.get("homepage", ""),
                "status": data.get("status", "Released"),
                "budget": data.get("budget", 0),
                "revenue": data.get("revenue", 0),
            }
    except Exception:
        pass
    return {}


# ── Helpers ───────────────────────────────────────────────────────────────────
def poster_url(path, size="w342"):
    if path:
        return f"https://image.tmdb.org/t/p/{size}{path}"
    return "https://placehold.co/342x513/1e293b/818cf8?text=🎬"


def backdrop_url(path, size="w780"):
    if path:
        return f"https://image.tmdb.org/t/p/{size}{path}"
    return ""


def recommend(title, df, sim, genres_f=None, year_f=None,
              min_rating=0.0, lang_f=None, n=5):
    hits = df[df["title"].str.lower() == title.lower()]
    if hits.empty:
        hits = df[df["title"].str.lower().str.contains(title.lower(), na=False)]
    
    out = []
    seen_ids = set()

    # Pass 1: Similarity-based recommendations
    if not hits.empty:
        idx = hits.index[0]
        seen_ids.add(df.iloc[idx]["movie_id"])
        scores = sorted(enumerate(sim[idx]), key=lambda x: x[1], reverse=True)[1:]
        
        for i, score in scores:
            row = df.iloc[i]
            if genres_f and not any(g in row["genres"] for g in genres_f):
                continue
            if year_f and not (year_f[0] <= row["year"] <= year_f[1]):
                continue
            if row["rating"] < min_rating:
                continue
            if lang_f and lang_f != "Any" and row["language"] != LANG_OPTIONS.get(lang_f):
                continue
            seen_ids.add(row["movie_id"])
            out.append({
                "title":         row["title"],
                "movie_id":      row["movie_id"],
                "poster_url":    poster_url(row["poster_path"]),
                "backdrop_url":  backdrop_url(row["backdrop_path"]),
                "rating":        row["rating"],
                "year":          row["year"],
                "genres":        row["genres"],
                "score":         round(score * 100, 1),
                "overview":      row["overview"],
                "language":      row["language"],
                "popularity":    row["popularity"],
                "vote_count":    row.get("vote_count", 0),
            })
            if len(out) >= n:
                return out

    # Pass 2: If strict similarity yields fewer than n results, fill with top-rated movies matching all filters
    candidate_df = df[~df["movie_id"].isin(seen_ids)].copy()
    if genres_f:
        candidate_df = candidate_df[candidate_df["genres"].apply(lambda gs: any(g in gs for g in genres_f))]
    if year_f:
        candidate_df = candidate_df[(candidate_df["year"] >= year_f[0]) & (candidate_df["year"] <= year_f[1])]
    if min_rating > 0.0:
        candidate_df = candidate_df[candidate_df["rating"] >= min_rating]
    if lang_f and lang_f != "Any":
        target_lang = LANG_OPTIONS.get(lang_f)
        if target_lang:
            candidate_df = candidate_df[candidate_df["language"] == target_lang]

    if not candidate_df.empty:
        # Sort by popularity & rating
        candidate_df = candidate_df.sort_values(by=["rating", "popularity"], ascending=[False, False])
        for _, row in candidate_df.iterrows():
            out.append({
                "title":         row["title"],
                "movie_id":      row["movie_id"],
                "poster_url":    poster_url(row["poster_path"]),
                "backdrop_url":  backdrop_url(row["backdrop_path"]),
                "rating":        row["rating"],
                "year":          row["year"],
                "genres":        row["genres"],
                "score":         85.0 if hits.empty else None,
                "overview":      row["overview"],
                "language":      row["language"],
                "popularity":    row["popularity"],
                "vote_count":    row.get("vote_count", 0),
            })
            if len(out) >= n:
                break

    return out


def movie_card_html(m, show_score=True):
    genre_chips = "".join(f'<span class="genre-chip">{g}</span>' for g in m.get("genres", [])[:3])
    score_html  = f'<span class="match-chip">🎯 {m["score"]}%</span>' if show_score and m.get("score") else ""
    return f"""
    <div class="movie-card">
        <img src="{m['poster_url']}" alt="{m['title']}">
        <div class="card-body">
            <div class="card-title">{m['title']}</div>
            <div class="card-meta">📅 {m['year']} · 🌍 {m.get('language','en').upper()}</div>
            <div style="margin-bottom:0.45rem">
                <span class="rating-chip">⭐ {m['rating']}</span>{score_html}
            </div>
            <div>{genre_chips}</div>
        </div>
    </div>"""


def render_movie_inspector(movie_dict: dict, user_email: str, user_favs: dict):
    """Renders a comprehensive, high-contrast Movie Inspection Panel."""
    m = movie_dict
    mid = m["movie_id"]
    is_fav = str(mid) in user_favs
    extra = fetch_movie_extra_details(mid)

    st.markdown('<div class="inspector-card">', unsafe_allow_html=True)
    c_img, c_info = st.columns([1, 2.5])

    with c_img:
        st.image(m["poster_url"], use_container_width=True)

    with c_info:
        # Title & Tagline
        tagline_html = f'<div class="inspector-tagline">“{extra["tagline"]}”</div>' if extra.get("tagline") else ""
        st.markdown(f"""
        <div class="inspector-title">{m['title']}</div>
        {tagline_html}
        """, unsafe_allow_html=True)

        # Meta Badges
        badges = [
            f"⭐ Rating: {m['rating']} / 10",
            f"📅 Year: {m['year']}",
            f"🌍 Language: {m.get('language','en').upper()}",
        ]
        if extra.get("runtime"):
            badges.append(f"⏱️ Runtime: {extra['runtime']} min")
        if extra.get("status"):
            badges.append(f"🏷️ Status: {extra['status']}")
        if m.get("popularity"):
            badges.append(f"🔥 Popularity: {int(m['popularity'])}")

        badge_html = "".join(f'<span class="meta-badge">{b}</span>' for b in badges)
        st.markdown(f'<div style="margin-bottom: 0.8rem;">{badge_html}</div>', unsafe_allow_html=True)

        # Genres
        genres_html = "".join(f'<span class="genre-chip" style="font-size:0.8rem;padding:3px 10px;">{g}</span>' for g in m.get("genres", []))
        st.markdown(f'<div style="margin-bottom: 1rem;">{genres_html}</div>', unsafe_allow_html=True)

        # Overview
        st.markdown("#### 📖 Synopsis")
        st.markdown(f'<div class="inspector-overview">{m.get("overview") or "No synopsis available."}</div>', unsafe_allow_html=True)

        # Cast & Crew
        if extra.get("director"):
            st.markdown(f"**🎬 Director:** `{extra['director']}`")
        if extra.get("cast"):
            cast_str = " · ".join(extra["cast"])
            st.markdown(f"**👥 Top Cast:** {cast_str}")

        st.markdown("<br>", unsafe_allow_html=True)

        # Interactive Actions
        act_col1, act_col2, act_col3 = st.columns([1.5, 1.2, 1])
        with act_col1:
            if st.button("🎯 Find Similar Movies", key="insp_rec_btn", use_container_width=True):
                st.session_state["recommend_target"] = m["title"]
                st.session_state["inspect_movie"] = None
                st.rerun()
        with act_col2:
            fav_label = "❤️ In Watchlist" if is_fav else "🤍 Add Watchlist"
            if st.button(fav_label, key="insp_fav_btn", use_container_width=True):
                if is_fav:
                    db.remove_from_watchlist(user_email, str(mid))
                else:
                    db.add_to_watchlist(user_email, m)
                st.rerun()
        with act_col3:
            if st.button("✖ Close", key="insp_close_btn", use_container_width=True):
                st.session_state["inspect_movie"] = None
                st.rerun()

    st.markdown('</div>', unsafe_allow_html=True)


def render_results_grid(results, user_email: str, user_favs: dict, cols_count=5, show_fav_btn=True, key_prefix="grid"):
    if not results:
        st.markdown("""<div class="empty-state"><div class="icon">🔍</div>
        <div class="msg">No movies matched your filters.</div>
        <div class="hint">Try widening the year range, lowering minimum rating, or clearing genre filters.</div></div>""",
        unsafe_allow_html=True)
        return

    cols = st.columns(cols_count)
    for idx, m in enumerate(results):
        with cols[idx % cols_count]:
            st.markdown(movie_card_html(m), unsafe_allow_html=True)
            mid = str(m["movie_id"])
            is_fav = mid in user_favs

            # Two interactive action buttons: Inspect & Save
            b_col1, b_col2 = st.columns(2)
            with b_col1:
                if st.button("🔍 Info", key=f"{key_prefix}_insp_{mid}_{idx}", use_container_width=True):
                    st.session_state["inspect_movie"] = m
                    st.rerun()
            with b_col2:
                if show_fav_btn:
                    fav_icon = "❤️" if is_fav else "🤍"
                    if st.button(fav_icon, key=f"{key_prefix}_fav_{mid}_{idx}", use_container_width=True):
                        if is_fav:
                            db.remove_from_watchlist(user_email, mid)
                        else:
                            db.add_to_watchlist(user_email, m)
                        st.rerun()


# ── Site Header ───────────────────────────────────────────────────────────────
user_favs = db.get_watchlist(user["email"])
user_hist = db.get_history(user["email"])

admin_badge = '<span class="admin-pill">🛡️ ADMIN</span>' if user["role"] == "admin" else ""
avatar_html = (
    f'<img src="{user["picture_url"]}" style="width:30px;height:30px;border-radius:50%;object-fit:cover;">'
    if user.get("picture_url")
    else user["avatar"]
)

h_left, h_right = st.columns([4.5, 1.5])
with h_left:
    st.markdown(f"""
    <div class="site-header">
      <div>
        <h1>{user['avatar']} CineMatch</h1>
        <div class="subtitle">Absolute Cinema · +10,000 Aura AI Recommender · No Cap 🔥</div>
      </div>
      <div class="welcome-badge">{avatar_html} Locked in {admin_badge}</div>
    </div>
    """, unsafe_allow_html=True)
with h_right:
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button(f"🪟 Favorites ({len(user_favs)})", use_container_width=True, key="open_fav_win_top"):
        st.session_state["show_fav_dialog"] = True
    if st.button("🚪 Sign Out", use_container_width=True):
        st.session_state.pop("auth_user_email", None)
        st.query_params.clear()
        st.rerun()

# ── Separate Favorites Window (Modal Dialog) ──────────────────────────────────
@st.dialog("❤️ Your Favorites Vault · Main Character Picks", width="large")
def show_favorites_window():
    favs = db.get_watchlist(user["email"])
    if not favs:
        st.info("Your Favorites Vault is empty, bestie. Hit 🤍 on any movie to lock it in!")
        return
    st.caption(f"🔥 {len(favs)} certified bangers saved in your vault. Let him cook!")
    fav_items = list(favs.values())
    cols = st.columns(3)
    for idx, m in enumerate(fav_items):
        with cols[idx % 3]:
            st.markdown(movie_card_html(m, show_score=False), unsafe_allow_html=True)
            c_a, c_b = st.columns(2)
            with c_a:
                if st.button("🔍 Info", key=f"dlg_insp_{m['movie_id']}_{idx}", use_container_width=True):
                    st.session_state["inspect_movie"] = m
                    st.session_state["show_fav_dialog"] = False
                    st.rerun()
            with c_b:
                if st.button("🗑️ Drop", key=f"dlg_del_{m['movie_id']}_{idx}", use_container_width=True):
                    db.remove_from_watchlist(user["email"], str(m["movie_id"]))
                    st.rerun()

if st.session_state.pop("show_fav_dialog", False):
    show_favorites_window()

# ── Load Data ─────────────────────────────────────────────────────────────────
with st.spinner("🎬 Cooking up the movie database… let him cook 🔥"):
    df, sim, gmap, all_genres = load_data()

if df.empty:
    st.error("❌ Could not load movie data. Please check your connection and refresh.")
    st.stop()

# ── Global Movie Inspector (renders when a movie is inspected) ────────────────
if st.session_state.get("inspect_movie"):
    st.markdown('<div class="section-header">🔍 Movie Details & Inspection</div>', unsafe_allow_html=True)
    render_movie_inspector(st.session_state["inspect_movie"], user["email"], user_favs)

# ── Stats Bar ─────────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f'<div class="stat-card"><div class="stat-number">{len(df):,}</div><div class="stat-label">Movies Indexed</div></div>', unsafe_allow_html=True)
with c2:
    st.markdown(f'<div class="stat-card"><div class="stat-number">{len(all_genres)}</div><div class="stat-label">Genres Available</div></div>', unsafe_allow_html=True)
with c3:
    st.markdown(f'<div class="stat-card"><div class="stat-number">{len(user_hist)}</div><div class="stat-label">Your Searches</div></div>', unsafe_allow_html=True)
with c4:
    st.markdown(f'<div class="stat-card"><div class="stat-number">{len(user_favs)}</div><div class="stat-label">Your Watchlist</div></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_labels = ["🎬 Discover (For You)", "🔍 Vibe & Multi-Search", "❤️ Favorites Vault", "🕐 Receipt History", "👤 Main Character"]
if user["role"] == "admin":
    tab_labels.append("🛡️ Admin Godmode")

tabs = st.tabs(tab_labels)
tab_discover, tab_search, tab_favs, tab_history, tab_profile = tabs[:5]
tab_admin = tabs[5] if user["role"] == "admin" else None

# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — DISCOVER
# ════════════════════════════════════════════════════════════════════════════
with tab_discover:
    st.markdown('<div class="section-header">🎬 Pick a Movie, Get Recommendations</div>', unsafe_allow_html=True)

    # Check if a target was set from the inspector
    default_movie_idx = 0
    if st.session_state.get("recommend_target"):
        target_name = st.session_state.pop("recommend_target")
        all_titles = list(df["title"].sort_values().values)
        if target_name in all_titles:
            default_movie_idx = all_titles.index(target_name)

    col_sel, col_btn = st.columns([4, 1])
    with col_sel:
        selected = st.selectbox("Choose a movie", df["title"].sort_values().values,
                                index=default_movie_idx,
                                label_visibility="collapsed",
                                placeholder="🔍 Type or select a movie…")
    with col_btn:
        go = st.button("🎯 Recommend", use_container_width=True)

    with st.expander("⚙️ Quick Filters (optional)", expanded=False):
        qf1, qf2, qf3 = st.columns(3)
        with qf1:
            q_genres = st.multiselect("Genres (Vibe Check)", all_genres, format_func=format_genre, placeholder="Any vibe", key="q_genres")
        with qf2:
            q_rating = st.slider("Min Rating", 0.0, 10.0, 0.0, 0.5, key="q_rating")
        with qf3:
            q_n = st.select_slider("# Results", options=[5, 10, 15, 20], value=5, key="q_n")

    if go and selected:
        with st.spinner(f'🎬 Finding movies similar to "{selected}"…'):
            results = recommend(
                selected, df, sim,
                genres_f=q_genres or None,
                min_rating=q_rating,
                n=q_n,
            )
            db.add_history(
                user["email"],
                selected,
                {"genres": q_genres, "min_rating": q_rating},
                [r["title"] for r in results],
            )
            st.session_state["last_discover_results"] = results
            st.session_state["last_discover_query"] = selected

    if st.session_state.get("last_discover_results"):
        q_lbl = st.session_state.get("last_discover_query", "")
        st.markdown(f'<div class="section-header">🎯 Recommended for "{q_lbl}"</div>', unsafe_allow_html=True)
        res = st.session_state["last_discover_results"]
        render_results_grid(res, user["email"], user_favs, cols_count=min(len(res), 5) or 5, key_prefix="disc")

    st.markdown('<div class="section-header">🔥 Trending Now</div>', unsafe_allow_html=True)
    trending = df.nlargest(10, "popularity").to_dict("records")
    trending_movies = [{
        "title": r["title"], "movie_id": r["movie_id"],
        "poster_url": poster_url(r["poster_path"]), "rating": r["rating"],
        "year": r["year"], "genres": r["genres"], "score": None,
        "overview": r["overview"], "language": r["language"],
        "popularity": r["popularity"], "vote_count": r.get("vote_count", 0),
    } for r in trending]
    render_results_grid(trending_movies, user["email"], user_favs, cols_count=5, key_prefix="trend")


# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — MULTI-SEARCH
# ════════════════════════════════════════════════════════════════════════════
with tab_search:
    st.markdown('<div class="section-header">🔍 Advanced Multi-Parameter Search</div>', unsafe_allow_html=True)
    st.caption("Combine multiple filters (Base Movie, Vibe Check, Year Range, Min Rating, Language, # Results) to find the perfect movie.")

    st.markdown('<div class="filter-panel">', unsafe_allow_html=True)
    r1c1, r1c2 = st.columns([2, 2])
    with r1c1:
        base_movie_options = ["None (Filter All Movies)"] + list(df["title"].sort_values().values)
        ms_movie = st.selectbox("Base Movie (Optional Similarity Anchor)", base_movie_options, key="ms_movie")
    with r1c2:
        ms_genres = st.multiselect("Required Genres / Vibe Check", all_genres, format_func=format_genre, key="ms_genres",
                                   placeholder="Leave empty for all genres")

    # Min/Max year calculation from dataset
    min_db_year = int(df["year"].min()) if not df.empty else 1980
    max_db_year = int(df["year"].max()) if not df.empty else 2026
    if min_db_year > 1980: min_db_year = 1980
    if max_db_year < 2026: max_db_year = 2026

    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    with r2c1:
        ms_year = st.slider("Release Year Range", min_db_year, max_db_year, (1995, max_db_year), key="ms_year")
    with r2c2:
        ms_rating = st.slider("Minimum Rating", 0.0, 10.0, 5.0, 0.5, key="ms_rating")
    with r2c3:
        ms_lang = st.selectbox("Language", list(LANG_OPTIONS.keys()), key="ms_lang")
    with r2c4:
        ms_n = st.select_slider("# Results", [5, 10, 15, 20], value=10, key="ms_n")
    st.markdown('</div>', unsafe_allow_html=True)

    c_btn1, c_btn2 = st.columns([2, 1])
    with c_btn1:
        ms_go = st.button("🚀 Search with All Filters", key="ms_go", use_container_width=True)
    with c_btn2:
        if st.button("🔄 Reset Search Filters", key="ms_reset", use_container_width=True):
            st.session_state.pop("last_ms_results", None)
            st.session_state.pop("last_ms_query", None)
            st.rerun()

    if ms_go:
        with st.spinner("🔍 Filtering database and calculating movie vibes…"):
            search_title = "" if ms_movie.startswith("None") else ms_movie
            ms_results = recommend(
                search_title, df, sim,
                genres_f=ms_genres or None,
                year_f=ms_year,
                min_rating=ms_rating,
                lang_f=ms_lang,
                n=ms_n,
            )
            db.add_history(
                user["email"],
                ms_movie,
                {"genres": ms_genres, "year": ms_year, "min_rating": ms_rating, "language": ms_lang, "count": ms_n},
                [r["title"] for r in ms_results],
            )
            st.session_state["last_ms_results"] = ms_results
            st.session_state["last_ms_query"] = ms_movie

        active = []
        if not ms_movie.startswith("None"): active.append(f"🎬 Base: {ms_movie}")
        if ms_genres: active.append(f"🎭 Genres: {', '.join(ms_genres)}")
        active.append(f"📅 Year: {ms_year[0]}–{ms_year[1]}")
        if ms_rating > 0: active.append(f"⭐ Min Rating: {ms_rating}")
        if ms_lang != "Any": active.append(f"🌍 Language: {ms_lang}")
        active.append(f"🔢 Count: {ms_n}")
        st.info("  ·  ".join(active))

    if st.session_state.get("last_ms_results") is not None:
        ms_results = st.session_state["last_ms_results"]
        ms_q = st.session_state.get("last_ms_query", "")
        st.markdown(f'<div class="section-header">🎯 {len(ms_results)} Results for "{ms_q}"</div>', unsafe_allow_html=True)
        for i in range(0, len(ms_results), 5):
            chunk = ms_results[i:i+5]
            render_results_grid(chunk, user["email"], user_favs, cols_count=len(chunk), key_prefix=f"ms_{i}")
    else:
        st.markdown('<div class="section-header">🎭 Browse by Genre</div>', unsafe_allow_html=True)
        browse_genre = st.selectbox("Pick a genre vibe to browse", all_genres, format_func=format_genre, key="browse_genre",
                                    label_visibility="collapsed")
        genre_movies_df = df[df["genres"].apply(lambda gs: browse_genre in gs)].nlargest(10, "rating")
        browse_list = [{
            "title": r["title"], "movie_id": r["movie_id"],
            "poster_url": poster_url(r["poster_path"]), "rating": r["rating"],
            "year": r["year"], "genres": r["genres"], "score": None,
            "overview": r["overview"], "language": r["language"],
            "popularity": r["popularity"], "vote_count": r.get("vote_count", 0),
        } for r in genre_movies_df.to_dict("records")]
        render_results_grid(browse_list, user["email"], user_favs, cols_count=5, key_prefix="browse")


# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — FAVORITES / WATCHLIST
# ════════════════════════════════════════════════════════════════════════════
with tab_favs:
    f_h1, f_h2 = st.columns([4, 1.5])
    with f_h1:
        st.markdown(f'<div class="section-header">❤️ Your Favorites Vault ({len(user_favs)}) · Absolute Cinema</div>',
                    unsafe_allow_html=True)
    with f_h2:
        if st.button("🪟 Open Separate Window", key="open_fav_win_tab", use_container_width=True):
            show_favorites_window()

    if not user_favs:
        st.markdown("""<div class="empty-state">
            <div class="icon">🤍</div>
            <div class="msg">Your watchlist is empty.</div>
            <div class="hint">Hit the 🤍 button on any movie card to add it to your personal collection.</div>
        </div>""", unsafe_allow_html=True)
    else:
        if st.button("🗑️ Clear Watchlist", key="clear_favs"):
            db.clear_watchlist(user["email"])
            st.rerun()

        fav_list = list(user_favs.values())
        cols = st.columns(5)
        for idx, m in enumerate(fav_list):
            with cols[idx % 5]:
                st.markdown(movie_card_html(m, show_score=False), unsafe_allow_html=True)
                st.caption(f"Saved: {m.get('added_at', '—')}")
                b_c1, b_c2 = st.columns(2)
                with b_c1:
                    if st.button("🔍 Info", key=f"fav_insp_{m['movie_id']}_{idx}", use_container_width=True):
                        st.session_state["inspect_movie"] = m
                        st.rerun()
                with b_c2:
                    if st.button("🗑️ Remove", key=f"del_fav_{m['movie_id']}_{idx}", use_container_width=True):
                        db.remove_from_watchlist(user["email"], str(m["movie_id"]))
                        st.rerun()


# ════════════════════════════════════════════════════════════════════════════
# TAB 4 — HISTORY
# ════════════════════════════════════════════════════════════════════════════
with tab_history:
    st.markdown(f'<div class="section-header">🕐 Recommendation History ({len(user_hist)} searches)</div>',
                unsafe_allow_html=True)

    if not user_hist:
        st.markdown("""<div class="empty-state">
            <div class="icon">🕐</div>
            <div class="msg">No searches yet.</div>
            <div class="hint">Your recommendation history will automatically be tracked here.</div>
        </div>""", unsafe_allow_html=True)
    else:
        _, hcol2 = st.columns([5, 1])
        with hcol2:
            if st.button("🗑️ Clear History", key="clear_hist"):
                db.clear_history(user["email"])
                st.rerun()

        for entry in user_hist:
            filters_summary = []
            f = entry.get("filters", {})
            if f.get("genres"):      filters_summary.append(f"🎭 {', '.join(f['genres'])}")
            if f.get("year"):        filters_summary.append(f"📅 {f['year'][0]}–{f['year'][1]}")
            if f.get("min_rating"):  filters_summary.append(f"⭐ ≥{f['min_rating']}")
            if f.get("language") and f["language"] != "Any":
                filters_summary.append(f"🌍 {f['language']}")

            filter_str = "  ·  ".join(filters_summary) if filters_summary else "No extra filters"
            results_str = "  ·  ".join(entry.get("results", [])[:3])
            if len(entry.get("results", [])) > 3:
                results_str += f"  +{len(entry['results'])-3} more"

            st.markdown(f"""
            <div class="history-item">
                <div class="history-time">🕐 {entry['timestamp']}</div>
                <div class="history-query">🔍 {entry['query']}</div>
                <div class="history-results" style="margin-top:0.35rem">
                    <span style="color:#818CF8;font-weight:600;">Filters:</span> {filter_str}
                </div>
                <div class="history-results">
                    <span style="color:#C084FC;font-weight:600;">Results:</span> {results_str or '—'}
                </div>
            </div>""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 5 — PROFILE
# ════════════════════════════════════════════════════════════════════════════
with tab_profile:
    st.markdown('<div class="section-header">👤 Your Profile</div>', unsafe_allow_html=True)

    left, right = st.columns([1, 2])

    with left:
        pic = (
            f'<img src="{user["picture_url"]}" style="width:85px;height:85px;border-radius:50%;object-fit:cover;margin-bottom:0.6rem;border:2px solid #818CF8;">'
            if user.get("picture_url")
            else f'<div class="profile-avatar">{user["avatar"]}</div>'
        )
        st.markdown(f"""
        <div class="profile-card">
            {pic}
            <div class="profile-name">{user['name']}</div>
            <div class="profile-username">@{user['username']} · {user['email']}</div>
            <div class="profile-bio">{user['bio']}</div>
            <hr style="margin:1.2rem 0;">
            <div style="color:#CBD5E1;font-size:0.85rem;line-height:1.6;">
                Auth: <strong style="color:#FFFFFF;">{user['auth_provider'].title()}</strong> · Role: <strong style="color:#F59E0B;">{user['role'].upper()}</strong><br>
                Member since {user['created_at']} · Logins: {user['login_count']}
            </div>
        </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f'<div class="stat-card"><div class="stat-number">{len(user_favs)}</div><div class="stat-label">Saved Watchlist</div></div>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f'<div class="stat-card"><div class="stat-number">{len(user_hist)}</div><div class="stat-label">Searches Made</div></div>', unsafe_allow_html=True)

    with right:
        st.markdown("#### ✏️ Edit Profile")
        with st.form("profile_form"):
            new_name       = st.text_input("Full Name", value=user["name"])
            new_username   = st.text_input("Username",  value=user["username"])
            new_bio        = st.text_area("Bio",        value=user["bio"], height=80)
            new_avatar     = st.selectbox("Avatar Emoji", AVATAR_OPTIONS,
                                          index=AVATAR_OPTIONS.index(user["avatar"])
                                          if user["avatar"] in AVATAR_OPTIONS else 0)
            new_fav_genres = st.multiselect("Favourite Genres (Your Vibe)", all_genres, format_func=format_genre,
                                            default=[g for g in user.get("fav_genres", []) if g in all_genres])

            if st.form_submit_button("💾 Save Changes", use_container_width=True):
                db.update_user_profile(
                    user["email"],
                    new_name or user["name"],
                    new_username or user["username"],
                    new_bio,
                    new_avatar,
                    new_fav_genres,
                )
                st.success("✅ Profile updated successfully!")
                st.rerun()

        if user.get("fav_genres"):
            st.markdown("#### 🎭 Your Favourite Genres")
            chips = "".join(f'<span class="genre-chip" style="font-size:0.85rem;padding:4px 12px;margin:3px;">{g}</span>'
                            for g in user["fav_genres"])
            st.markdown(f'<div style="margin-top:0.6rem">{chips}</div>', unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("#### 🎬 Top Recommendations Based on Your Favorite Genres")
            fav_genre_df = df[df["genres"].apply(
                lambda gs: any(g in gs for g in user["fav_genres"])
            )].nlargest(5, "rating")
            if not fav_genre_df.empty:
                pick_list = [{
                    "title": r["title"], "movie_id": r["movie_id"],
                    "poster_url": poster_url(r["poster_path"]), "rating": r["rating"],
                    "year": r["year"], "genres": r["genres"], "score": None,
                    "overview": r["overview"], "language": r["language"],
                    "popularity": r["popularity"], "vote_count": r.get("vote_count", 0),
                } for r in fav_genre_df.to_dict("records")]
                render_results_grid(pick_list, user["email"], user_favs, cols_count=5, key_prefix="prof_pick")


# ════════════════════════════════════════════════════════════════════════════
# TAB 6 — ADMIN PANEL (Admin Only)
# ════════════════════════════════════════════════════════════════════════════
if tab_admin is not None:
    with tab_admin:
        st.markdown('<div class="section-header">🛡️ Admin Panel — Platform Monitor</div>', unsafe_allow_html=True)

        all_users = db.get_all_users()
        all_wl    = db.get_all_watchlists()
        all_hist  = db.get_all_history()

        a1, a2, a3, a4 = st.columns(4)
        with a1:
            st.markdown(f'<div class="stat-card"><div class="stat-number">{len(all_users)}</div><div class="stat-label">Registered Users</div></div>', unsafe_allow_html=True)
        with a2:
            st.markdown(f'<div class="stat-card"><div class="stat-number">{len(all_wl)}</div><div class="stat-label">Total Watchlist Items</div></div>', unsafe_allow_html=True)
        with a3:
            st.markdown(f'<div class="stat-card"><div class="stat-number">{len(all_hist)}</div><div class="stat-label">Total Searches</div></div>', unsafe_allow_html=True)
        with a4:
            unique_saved = len({w["movie_id"] for w in all_wl})
            st.markdown(f'<div class="stat-card"><div class="stat-number">{unique_saved}</div><div class="stat-label">Unique Saved Movies</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── 1. Users Monitor ──────────────────────────────────────────────────
        st.markdown('<div class="section-header">👥 All Available Users</div>', unsafe_allow_html=True)
        if all_users:
            users_df = pd.DataFrame(all_users)[
                ["name", "email", "auth_provider", "role", "login_count", "watchlist_count", "search_count", "last_login"]
            ]
            st.dataframe(users_df, use_container_width=True, hide_index=True)

            u_col1, u_col2 = st.columns([2, 1])
            with u_col1:
                inspect_email = st.selectbox(
                    "Inspect User Watchlist & History",
                    [u["email"] for u in all_users],
                    key="admin_inspect_user",
                )
            with u_col2:
                target_u = next((u for u in all_users if u["email"] == inspect_email), None)
                if target_u:
                    new_role = st.selectbox("Role", ["user", "admin"],
                                            index=0 if target_u["role"] == "user" else 1,
                                            key="admin_role_sel")
                    if st.button("Update Role", key="admin_role_btn", use_container_width=True):
                        db.set_user_role(inspect_email, new_role)
                        st.success(f"Updated {inspect_email} role to {new_role}.")
                        st.rerun()

            if inspect_email:
                u_wl = db.get_watchlist(inspect_email)
                u_hi = db.get_history(inspect_email, limit=20)
                st.caption(f"**{inspect_email}** — Watchlist: {len(u_wl)} movies | Recent Searches: {len(u_hi)}")
                if u_wl:
                    st.dataframe(
                        pd.DataFrame(list(u_wl.values()))[["title", "year", "rating", "added_at"]],
                        use_container_width=True, hide_index=True,
                    )

        # ── 2. Watchlist Monitor ──────────────────────────────────────────────
        st.markdown('<div class="section-header">❤️ Global Watchlist Monitor</div>', unsafe_allow_html=True)
        if all_wl:
            wl_df = pd.DataFrame(all_wl)[["user_email", "title", "year", "rating", "added_at"]]
            st.dataframe(wl_df, use_container_width=True, hide_index=True)

            top_movies = wl_df["title"].value_counts().head(10)
            st.markdown("#### 📊 Top Watchlisted Movies")
            st.bar_chart(top_movies)
        else:
            st.info("No watchlist items saved by users yet.")

        # ── 3. Global Search Activity & CSV Export ────────────────────────────
        st.markdown('<div class="section-header">📈 Overall Search Activity & Data Export</div>', unsafe_allow_html=True)
        if all_hist:
            hist_df = pd.DataFrame(all_hist)[["user_email", "query", "timestamp"]]
            st.dataframe(hist_df, use_container_width=True, hide_index=True)

        exp1, exp2, exp3 = st.columns(3)
        with exp1:
            if all_users:
                st.download_button(
                    "⬇️ Export Users CSV",
                    pd.DataFrame(all_users).to_csv(index=False).encode("utf-8"),
                    file_name="cinematch_users.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
        with exp2:
            if all_wl:
                st.download_button(
                    "⬇️ Export Watchlists CSV",
                    pd.DataFrame(all_wl).to_csv(index=False).encode("utf-8"),
                    file_name="cinematch_watchlists.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
        with exp3:
            if all_hist:
                st.download_button(
                    "⬇️ Export History CSV",
                    pd.DataFrame(all_hist).to_csv(index=False).encode("utf-8"),
                    file_name="cinematch_history.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center;color:#CBD5E1;padding:1.5rem;font-size:0.9rem">
    🎬 <strong style="color:#818CF8">CineMatch</strong> · AI-Powered Movie Recommender ·
    Data from <a href="https://www.themoviedb.org/" style="color:#818CF8;text-decoration:none;font-weight:600;">TMDb</a>
</div>
""", unsafe_allow_html=True)
