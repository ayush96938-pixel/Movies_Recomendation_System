# =============================================================================
# 🎬 CineMatch — AI Movie Recommender  |  Built by Ayush Singh
# =============================================================================
import streamlit as st
import requests
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import time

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

# ── Page setup ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CineMatch · AI Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Global ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}
.stApp {
    background: linear-gradient(135deg, #0f0f1a 0%, #1a0a2e 50%, #0f1a2e 100%);
    min-height: 100vh;
}
.block-container { padding: 1.5rem 2rem 3rem 2rem !important; max-width: 1400px; }

/* ── Hide default streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }

/* ── Header ── */
.site-header {
    background: linear-gradient(135deg, rgba(102,126,234,0.15) 0%, rgba(118,75,162,0.15) 100%);
    border: 1px solid rgba(102,126,234,0.3);
    backdrop-filter: blur(20px);
    border-radius: 20px;
    padding: 1.5rem 2.5rem;
    margin-bottom: 1.5rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    box-shadow: 0 8px 32px rgba(102,126,234,0.1);
}
.site-header h1 {
    background: linear-gradient(135deg, #667eea, #f093fb);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-size: 2rem;
    font-weight: 700;
    margin: 0;
}
.site-header .subtitle { color: #aaa; font-size: 0.9rem; margin-top: 0.2rem; }
.welcome-badge {
    background: linear-gradient(135deg, rgba(240,147,251,0.15), rgba(102,126,234,0.15));
    border: 1px solid rgba(240,147,251,0.3);
    border-radius: 50px;
    padding: 0.5rem 1.2rem;
    color: #f093fb;
    font-weight: 600;
    font-size: 0.95rem;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(255,255,255,0.03);
    border-radius: 15px;
    padding: 6px;
    border: 1px solid rgba(255,255,255,0.08);
    gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 10px;
    color: #888;
    font-weight: 500;
    padding: 0.5rem 1.2rem;
    transition: all 0.3s ease;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #667eea, #764ba2) !important;
    color: white !important;
}
.stTabs [data-baseweb="tab-panel"] { padding-top: 1.5rem; }

/* ── Movie cards ── */
.movie-grid { display: flex; flex-wrap: wrap; gap: 1.2rem; }
.movie-card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px;
    overflow: hidden;
    backdrop-filter: blur(10px);
    transition: transform 0.3s ease, box-shadow 0.3s ease, border-color 0.3s ease;
    width: 100%;
    cursor: pointer;
}
.movie-card:hover {
    transform: translateY(-6px);
    box-shadow: 0 20px 40px rgba(102,126,234,0.25);
    border-color: rgba(102,126,234,0.5);
}
.movie-card img {
    width: 100%;
    aspect-ratio: 2/3;
    object-fit: cover;
    display: block;
}
.card-body { padding: 0.8rem; }
.card-title {
    color: #e0e0e0;
    font-weight: 600;
    font-size: 0.9rem;
    margin-bottom: 0.4rem;
    line-height: 1.3;
    min-height: 2.6em;
    overflow: hidden;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
}
.card-meta { color: #888; font-size: 0.75rem; margin-bottom: 0.4rem; }
.rating-chip {
    display: inline-block;
    background: linear-gradient(135deg, #f7971e, #ffd200);
    color: #000;
    font-size: 0.7rem;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 20px;
}
.match-chip {
    display: inline-block;
    background: linear-gradient(135deg, #667eea, #764ba2);
    color: #fff;
    font-size: 0.7rem;
    font-weight: 600;
    padding: 2px 7px;
    border-radius: 20px;
    margin-left: 4px;
}
.genre-chip {
    display: inline-block;
    background: rgba(102,126,234,0.15);
    border: 1px solid rgba(102,126,234,0.3);
    color: #667eea;
    font-size: 0.65rem;
    padding: 1px 6px;
    border-radius: 20px;
    margin: 1px;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    padding: 0.6rem 1.5rem !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 15px rgba(102,126,234,0.3) !important;
    font-size: 0.95rem !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(102,126,234,0.5) !important;
}

/* ── Inputs ── */
.stSelectbox > div > div,
.stMultiSelect > div > div,
.stSlider > div {
    background: rgba(255,255,255,0.05) !important;
    border-color: rgba(255,255,255,0.1) !important;
    border-radius: 10px !important;
    color: #e0e0e0 !important;
}
.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
    background: rgba(255,255,255,0.05) !important;
    border-color: rgba(255,255,255,0.1) !important;
    border-radius: 10px !important;
    color: #e0e0e0 !important;
}
.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
    border-color: #667eea !important;
    box-shadow: 0 0 0 2px rgba(102,126,234,0.3) !important;
}
label { color: #bbb !important; }

/* ── Section headers ── */
.section-header {
    color: #e0e0e0;
    font-size: 1.3rem;
    font-weight: 700;
    margin: 1.5rem 0 1rem 0;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.section-header::after {
    content: '';
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, rgba(102,126,234,0.5), transparent);
    margin-left: 0.5rem;
}

/* ── Stats cards ── */
.stat-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px;
    padding: 1.2rem;
    text-align: center;
    backdrop-filter: blur(10px);
}
.stat-number {
    font-size: 2rem;
    font-weight: 700;
    background: linear-gradient(135deg, #667eea, #f093fb);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.stat-label { color: #888; font-size: 0.8rem; margin-top: 0.3rem; }

/* ── History items ── */
.history-item {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-left: 3px solid #667eea;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.8rem;
    transition: all 0.3s ease;
}
.history-item:hover {
    background: rgba(102,126,234,0.08);
    border-left-color: #f093fb;
}
.history-time { color: #666; font-size: 0.75rem; margin-bottom: 0.4rem; }
.history-query { color: #e0e0e0; font-weight: 600; font-size: 1rem; }
.history-results { color: #888; font-size: 0.8rem; margin-top: 0.3rem; }

/* ── Profile card ── */
.profile-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 20px;
    padding: 2rem;
    text-align: center;
    backdrop-filter: blur(20px);
}
.profile-avatar { font-size: 4rem; margin-bottom: 0.5rem; }
.profile-name { color: #e0e0e0; font-size: 1.5rem; font-weight: 700; }
.profile-username { color: #667eea; font-size: 0.9rem; margin-bottom: 0.5rem; }
.profile-bio { color: #888; font-size: 0.9rem; }

/* ── Empty state ── */
.empty-state {
    text-align: center;
    padding: 4rem 2rem;
    color: #555;
}
.empty-state .icon { font-size: 3rem; margin-bottom: 1rem; }
.empty-state .msg { font-size: 1.1rem; color: #666; }
.empty-state .hint { font-size: 0.85rem; color: #444; margin-top: 0.5rem; }

/* ── Filter panel ── */
.filter-panel {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1.5rem;
}

/* ── Divider ── */
hr { border-color: rgba(255,255,255,0.08) !important; }

/* ── Spinner ── */
.stSpinner > div { border-top-color: #667eea !important; }

/* ── Success / error ── */
.stSuccess { background: rgba(0,210,100,0.1) !important; border-color: rgba(0,210,100,0.3) !important; }
.stError   { background: rgba(255,80,80,0.1) !important; border-color: rgba(255,80,80,0.3) !important; }
.stInfo    { background: rgba(102,126,234,0.1) !important; border-color: rgba(102,126,234,0.3) !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: rgba(255,255,255,0.03); }
::-webkit-scrollbar-thumb { background: rgba(102,126,234,0.4); border-radius: 10px; }
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
def _init():
    defaults = {
        "user": {
            "name":    "Ayush Singh",
            "username": "ayush96938",
            "bio":     "Movie enthusiast & tech lover 🎬",
            "avatar":  "🎭",
            "joined":  datetime.now().strftime("%B %Y"),
            "fav_genres": [],
        },
        "favorites": {},   # str(movie_id) -> dict
        "history":   [],   # list of dicts
        "rec_count": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init()

# ── Data pipeline ─────────────────────────────────────────────────────────────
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
                    "language":    m.get("original_language", "en"),
                    "poster_path": m.get("poster_path", ""),
                    "overview":    overview[:220] + ("…" if len(overview) > 220 else ""),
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

# ── Helpers ───────────────────────────────────────────────────────────────────
def poster_url(path, size="w342"):
    if path:
        return f"https://image.tmdb.org/t/p/{size}{path}"
    return "https://placehold.co/342x513/1a1a2e/667eea?text=🎬"

def stars(rating):
    filled = int(round(rating / 2))
    return "★" * filled + "☆" * (5 - filled)

def recommend(title, df, sim, genres_f=None, year_f=None,
              min_rating=0.0, lang_f=None, n=5):
    hits = df[df["title"].str.lower() == title.lower()]
    if hits.empty:
        hits = df[df["title"].str.lower().str.contains(title.lower(), na=False)]
    if hits.empty:
        return []
    idx    = hits.index[0]
    scores = sorted(enumerate(sim[idx]), key=lambda x: x[1], reverse=True)[1:]
    out    = []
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
        out.append({
            "title":     row["title"],
            "movie_id":  row["movie_id"],
            "poster_url": poster_url(row["poster_path"]),
            "rating":    row["rating"],
            "year":      row["year"],
            "genres":    row["genres"],
            "score":     round(score * 100, 1),
            "overview":  row["overview"],
            "language":  row["language"],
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
            <div class="card-meta">{m['year']} · {m.get('language','en').upper()}</div>
            <div style="margin-bottom:0.4rem">
                <span class="rating-chip">⭐ {m['rating']}</span>{score_html}
            </div>
            <div>{genre_chips}</div>
        </div>
    </div>"""

def render_results_grid(results, cols_count=5, show_fav_btn=True):
    if not results:
        st.markdown("""<div class="empty-state"><div class="icon">🔍</div>
        <div class="msg">No movies matched your filters.</div>
        <div class="hint">Try widening the year range or removing genre filters.</div></div>""",
        unsafe_allow_html=True)
        return

    cols = st.columns(cols_count)
    for idx, m in enumerate(results):
        with cols[idx % cols_count]:
            st.markdown(movie_card_html(m), unsafe_allow_html=True)
            if show_fav_btn:
                is_fav = str(m["movie_id"]) in st.session_state.favorites
                label  = "❤️ Saved" if is_fav else "🤍 Save"
                if st.button(label, key=f"fav_{m['movie_id']}_{idx}_{time.time_ns()}",
                             use_container_width=True):
                    mid = str(m["movie_id"])
                    if is_fav:
                        st.session_state.favorites.pop(mid, None)
                    else:
                        st.session_state.favorites[mid] = {**m, "added_at": datetime.now().strftime("%d %b %Y, %H:%M")}
                    st.rerun()

# ── Site header ───────────────────────────────────────────────────────────────
user = st.session_state.user
st.markdown(f"""
<div class="site-header">
  <div>
    <h1>{user['avatar']} CineMatch</h1>
    <div class="subtitle">AI-powered movie recommendations · Built by <strong style="color:#667eea">Ayush Singh</strong></div>
  </div>
  <div class="welcome-badge">👋 Welcome back, {user['name'].split()[0]}!</div>
</div>
""", unsafe_allow_html=True)

# ── Load data ─────────────────────────────────────────────────────────────────
with st.spinner("🎬 Loading movie database — first visit takes ~30s…"):
    df, sim, gmap, all_genres = load_data()

if df.empty:
    st.error("❌ Could not load movie data. Please check your connection and refresh.")
    st.stop()

# ── Stats bar ─────────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f'<div class="stat-card"><div class="stat-number">{len(df):,}</div><div class="stat-label">Movies Indexed</div></div>', unsafe_allow_html=True)
with c2:
    st.markdown(f'<div class="stat-card"><div class="stat-number">{len(all_genres)}</div><div class="stat-label">Genres Available</div></div>', unsafe_allow_html=True)
with c3:
    st.markdown(f'<div class="stat-card"><div class="stat-number">{st.session_state.rec_count}</div><div class="stat-label">Recommendations Made</div></div>', unsafe_allow_html=True)
with c4:
    st.markdown(f'<div class="stat-card"><div class="stat-number">{len(st.session_state.favorites)}</div><div class="stat-label">Saved Favourites</div></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_discover, tab_search, tab_favs, tab_history, tab_profile = st.tabs([
    "🎬 Discover", "🔍 Multi-Search", "❤️ Favorites",
    "🕐 History", "👤 Profile"
])

# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — DISCOVER
# ════════════════════════════════════════════════════════════════════════════
with tab_discover:
    st.markdown('<div class="section-header">🎬 Pick a Movie, Get Recommendations</div>', unsafe_allow_html=True)

    col_sel, col_btn = st.columns([4, 1])
    with col_sel:
        selected = st.selectbox("Choose a movie", df["title"].sort_values().values,
                                label_visibility="collapsed",
                                placeholder="🔍 Type or select a movie…")
    with col_btn:
        st.markdown("<br>", unsafe_allow_html=True)
        go = st.button("🎯 Recommend", use_container_width=True)

    # Quick-filter row
    with st.expander("⚙️ Quick Filters (optional)", expanded=False):
        qf1, qf2, qf3 = st.columns(3)
        with qf1:
            q_genres = st.multiselect("Genres", all_genres, placeholder="Any genre", key="q_genres")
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
            st.session_state.rec_count += 1
            st.session_state.history.insert(0, {
                "query":     selected,
                "filters":   {"genres": q_genres, "min_rating": q_rating},
                "results":   [r["title"] for r in results],
                "timestamp": datetime.now().strftime("%d %b %Y, %H:%M"),
            })

        st.markdown(f'<div class="section-header">🎯 Recommended for "{selected}"</div>', unsafe_allow_html=True)
        render_results_grid(results, cols_count=min(len(results), 5) or 5)

    # Trending now
    st.markdown('<div class="section-header">🔥 Trending Now</div>', unsafe_allow_html=True)
    trending = df.nlargest(10, "popularity").to_dict("records")
    trending_movies = [{
        "title": r["title"], "movie_id": r["movie_id"],
        "poster_url": poster_url(r["poster_path"]), "rating": r["rating"],
        "year": r["year"], "genres": r["genres"], "score": None, "overview": r["overview"],
    } for r in trending]
    render_results_grid(trending_movies, cols_count=5)


# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — MULTI-SEARCH
# ════════════════════════════════════════════════════════════════════════════
with tab_search:
    st.markdown('<div class="section-header">🔍 Advanced Multi-Parameter Search</div>', unsafe_allow_html=True)
    st.caption("Combine multiple filters to find the perfect movie recommendations.")

    # Filter panel
    st.markdown('<div class="filter-panel">', unsafe_allow_html=True)
    r1c1, r1c2 = st.columns([2, 2])
    with r1c1:
        ms_movie = st.selectbox("Base Movie", df["title"].sort_values().values,
                                key="ms_movie", label_visibility="visible")
    with r1c2:
        ms_genres = st.multiselect("Required Genres (match any)",
                                   all_genres, key="ms_genres",
                                   placeholder="Leave empty for all genres")

    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    with r2c1:
        ms_year = st.slider("Release Year Range", 1980, 2026, (2000, 2026), key="ms_year")
    with r2c2:
        ms_rating = st.slider("Minimum Rating", 0.0, 10.0, 5.0, 0.5, key="ms_rating")
    with r2c3:
        ms_lang = st.selectbox("Language", list(LANG_OPTIONS.keys()), key="ms_lang")
    with r2c4:
        ms_n = st.select_slider("# Results", [5, 10, 15, 20], value=10, key="ms_n")
    st.markdown('</div>', unsafe_allow_html=True)

    ms_go = st.button("🚀 Search with All Filters", use_container_width=False, key="ms_go")

    if ms_go:
        with st.spinner("🔍 Applying multi-parameter search…"):
            ms_results = recommend(
                ms_movie, df, sim,
                genres_f=ms_genres or None,
                year_f=ms_year,
                min_rating=ms_rating,
                lang_f=ms_lang,
                n=ms_n,
            )
            st.session_state.rec_count += 1
            st.session_state.history.insert(0, {
                "query": ms_movie,
                "filters": {
                    "genres": ms_genres, "year": ms_year,
                    "min_rating": ms_rating, "language": ms_lang,
                },
                "results":   [r["title"] for r in ms_results],
                "timestamp": datetime.now().strftime("%d %b %Y, %H:%M"),
            })

        # Active filters summary
        active = []
        if ms_genres: active.append(f"🎭 Genres: {', '.join(ms_genres)}")
        active.append(f"📅 Year: {ms_year[0]}–{ms_year[1]}")
        if ms_rating > 0: active.append(f"⭐ Min Rating: {ms_rating}")
        if ms_lang != "Any": active.append(f"🌍 Language: {ms_lang}")
        st.info("  ·  ".join(active))

        st.markdown(f'<div class="section-header">🎯 {len(ms_results)} Results for "{ms_movie}"</div>',
                    unsafe_allow_html=True)

        if ms_results:
            # Show full detail for multi-search results
            for i in range(0, len(ms_results), 5):
                chunk = ms_results[i:i+5]
                render_results_grid(chunk, cols_count=len(chunk))
        else:
            st.markdown("""<div class="empty-state">
                <div class="icon">🎭</div>
                <div class="msg">No movies matched all your filters.</div>
                <div class="hint">Try widening the year range, lowering min rating, or removing genre filters.</div>
            </div>""", unsafe_allow_html=True)

    else:
        # Browse by genre
        st.markdown('<div class="section-header">🎭 Browse by Genre</div>', unsafe_allow_html=True)
        browse_genre = st.selectbox("Pick a genre to browse", all_genres, key="browse_genre",
                                    label_visibility="collapsed")
        genre_movies_df = df[df["genres"].apply(lambda gs: browse_genre in gs)].nlargest(10, "rating")
        browse_list = [{
            "title": r["title"], "movie_id": r["movie_id"],
            "poster_url": poster_url(r["poster_path"]), "rating": r["rating"],
            "year": r["year"], "genres": r["genres"], "score": None, "overview": r["overview"],
        } for r in genre_movies_df.to_dict("records")]
        if browse_list:
            render_results_grid(browse_list, cols_count=5)
        else:
            st.info("No movies found for this genre in the current dataset.")


# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — FAVORITES
# ════════════════════════════════════════════════════════════════════════════
with tab_favs:
    favs = st.session_state.favorites
    st.markdown(f'<div class="section-header">❤️ Your Saved Movies ({len(favs)})</div>',
                unsafe_allow_html=True)

    if not favs:
        st.markdown("""<div class="empty-state">
            <div class="icon">🤍</div>
            <div class="msg">No saved movies yet.</div>
            <div class="hint">Hit the 🤍 button on any movie card to save it here.</div>
        </div>""", unsafe_allow_html=True)
    else:
        # Clear all button
        if st.button("🗑️ Clear All Favorites", key="clear_favs"):
            st.session_state.favorites = {}
            st.rerun()

        fav_list = list(favs.values())
        cols = st.columns(5)
        for idx, m in enumerate(fav_list):
            with cols[idx % 5]:
                st.markdown(movie_card_html(m, show_score=False), unsafe_allow_html=True)
                st.caption(f"Saved: {m.get('added_at', '—')}")
                if st.button("🗑️ Remove", key=f"del_fav_{m['movie_id']}_{idx}",
                             use_container_width=True):
                    st.session_state.favorites.pop(str(m["movie_id"]), None)
                    st.rerun()


# ════════════════════════════════════════════════════════════════════════════
# TAB 4 — HISTORY
# ════════════════════════════════════════════════════════════════════════════
with tab_history:
    history = st.session_state.history
    st.markdown(f'<div class="section-header">🕐 Recommendation History ({len(history)} searches)</div>',
                unsafe_allow_html=True)

    if not history:
        st.markdown("""<div class="empty-state">
            <div class="icon">🕐</div>
            <div class="msg">No searches yet.</div>
            <div class="hint">Your recommendation history will appear here.</div>
        </div>""", unsafe_allow_html=True)
    else:
        hcol1, hcol2 = st.columns([5, 1])
        with hcol2:
            if st.button("🗑️ Clear History", key="clear_hist"):
                st.session_state.history = []
                st.rerun()

        for entry in history:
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
                <div class="history-results" style="margin-top:0.3rem">
                    <span style="color:#667eea">Filters:</span> {filter_str}
                </div>
                <div class="history-results">
                    <span style="color:#764ba2">Results:</span> {results_str or '—'}
                </div>
            </div>""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 5 — PROFILE
# ════════════════════════════════════════════════════════════════════════════
with tab_profile:
    st.markdown('<div class="section-header">👤 Your Profile</div>', unsafe_allow_html=True)

    left, right = st.columns([1, 2])

    with left:
        u = st.session_state.user
        st.markdown(f"""
        <div class="profile-card">
            <div class="profile-avatar">{u['avatar']}</div>
            <div class="profile-name">{u['name']}</div>
            <div class="profile-username">@{u['username']}</div>
            <div class="profile-bio">{u['bio']}</div>
            <hr style="margin:1rem 0; border-color:rgba(255,255,255,0.1)">
            <div style="color:#888;font-size:0.8rem">Member since {u['joined']}</div>
        </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f'<div class="stat-card"><div class="stat-number">{st.session_state.rec_count}</div><div class="stat-label">Total Recommendations</div></div>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f'<div class="stat-card"><div class="stat-number">{len(st.session_state.favorites)}</div><div class="stat-label">Saved Favorites</div></div>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f'<div class="stat-card"><div class="stat-number">{len(st.session_state.history)}</div><div class="stat-label">Searches Made</div></div>', unsafe_allow_html=True)

    with right:
        st.markdown("#### ✏️ Edit Profile")
        with st.form("profile_form"):
            new_name    = st.text_input("Full Name",     value=u["name"])
            new_username = st.text_input("Username",     value=u["username"])
            new_bio     = st.text_area("Bio",            value=u["bio"], height=80)
            new_avatar  = st.selectbox("Avatar Emoji",   AVATAR_OPTIONS,
                                       index=AVATAR_OPTIONS.index(u["avatar"])
                                       if u["avatar"] in AVATAR_OPTIONS else 0)
            new_fav_genres = st.multiselect("Favourite Genres",
                                            all_genres,
                                            default=u.get("fav_genres", []))

            saved = st.form_submit_button("💾 Save Changes", use_container_width=True)
            if saved:
                st.session_state.user.update({
                    "name":       new_name or u["name"],
                    "username":   new_username or u["username"],
                    "bio":        new_bio,
                    "avatar":     new_avatar,
                    "fav_genres": new_fav_genres,
                })
                st.success("✅ Profile updated successfully!")
                st.rerun()

        # Favourite genres quick-view
        if u.get("fav_genres"):
            st.markdown("#### 🎭 Your Favourite Genres")
            chips = "".join(f'<span class="genre-chip" style="font-size:0.85rem;padding:4px 10px">{g}</span>'
                            for g in u["fav_genres"])
            st.markdown(f'<div style="margin-top:0.5rem">{chips}</div>', unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("#### 🎬 Top Picks for Your Genres")
            fav_genre_df = df[df["genres"].apply(
                lambda gs: any(g in gs for g in u["fav_genres"])
            )].nlargest(5, "rating")
            if not fav_genre_df.empty:
                pick_list = [{
                    "title": r["title"], "movie_id": r["movie_id"],
                    "poster_url": poster_url(r["poster_path"]), "rating": r["rating"],
                    "year": r["year"], "genres": r["genres"], "score": None, "overview": r["overview"],
                } for r in fav_genre_df.to_dict("records")]
                render_results_grid(pick_list, cols_count=5)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center;color:#444;padding:1rem;font-size:0.85rem">
    🎬 <strong style="color:#667eea">CineMatch</strong> · AI-Powered Movie Recommender ·
    Built with ❤️ by <strong style="color:#f093fb">Ayush Singh</strong> ·
    Data from <a href="https://www.themoviedb.org/" style="color:#667eea;text-decoration:none">TMDb</a>
</div>
""", unsafe_allow_html=True)
