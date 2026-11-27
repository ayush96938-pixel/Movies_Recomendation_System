"""
db.py — SQLite persistence layer for CineMatch.
Stores users, watchlists (favorites), and search history across sessions
so both individual users and the Admin Panel have persistent data.
"""
import json
import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).parent / "cinematch.db"


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create tables if they do not exist."""
    with _conn() as con:
        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                email         TEXT PRIMARY KEY,
                name          TEXT NOT NULL,
                username      TEXT NOT NULL,
                bio           TEXT DEFAULT 'Movie enthusiast & tech lover 🎬',
                avatar        TEXT DEFAULT '🎭',
                picture_url   TEXT DEFAULT '',
                fav_genres    TEXT DEFAULT '[]',
                auth_provider TEXT DEFAULT 'google',
                role          TEXT DEFAULT 'user',
                created_at    TEXT NOT NULL,
                last_login    TEXT NOT NULL,
                login_count   INTEGER DEFAULT 1
            );

            CREATE TABLE IF NOT EXISTS watchlist (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                user_email  TEXT NOT NULL,
                movie_id    TEXT NOT NULL,
                title       TEXT NOT NULL,
                poster_url  TEXT DEFAULT '',
                rating      REAL DEFAULT 0.0,
                year        INTEGER DEFAULT 2000,
                genres      TEXT DEFAULT '[]',
                added_at    TEXT NOT NULL,
                UNIQUE(user_email, movie_id)
            );

            CREATE TABLE IF NOT EXISTS search_history (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                user_email  TEXT NOT NULL,
                query       TEXT NOT NULL,
                filters     TEXT DEFAULT '{}',
                results     TEXT DEFAULT '[]',
                timestamp   TEXT NOT NULL
            );
            """
        )


def _now() -> str:
    return datetime.now().strftime("%d %b %Y, %H:%M")


def _row_to_user(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["fav_genres"] = json.loads(d.get("fav_genres") or "[]")
    return d


# ── Users ─────────────────────────────────────────────────────────────────────
def upsert_user(
    email: str,
    name: str,
    picture_url: str = "",
    auth_provider: str = "google",
    role: str = "user",
) -> dict:
    """Insert a new user or update last_login / login_count on sign-in."""
    email = email.strip().lower()
    username = email.split("@")[0]
    now = _now()
    with _conn() as con:
        existing = con.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        if existing:
            # Preserve custom role if already admin, or upgrade if configured admin
            final_role = "admin" if (existing["role"] == "admin" or role == "admin") else "user"
            con.execute(
                """
                UPDATE users
                SET last_login = ?,
                    login_count = login_count + 1,
                    picture_url = CASE WHEN ? != '' THEN ? ELSE picture_url END,
                    auth_provider = ?,
                    role = ?
                WHERE email = ?
                """,
                (now, picture_url, picture_url, auth_provider, final_role, email),
            )
        else:
            con.execute(
                """
                INSERT INTO users (email, name, username, picture_url, auth_provider, role, created_at, last_login, login_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (email, name, username, picture_url, auth_provider, role, now, now),
            )
        row = con.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
    return _row_to_user(row)


def get_user(email: str) -> dict | None:
    with _conn() as con:
        row = con.execute("SELECT * FROM users WHERE email = ?", (email.strip().lower(),)).fetchone()
    return _row_to_user(row) if row else None


def update_user_profile(email: str, name: str, username: str, bio: str, avatar: str, fav_genres: list[str]) -> dict | None:
    with _conn() as con:
        con.execute(
            """
            UPDATE users
            SET name = ?, username = ?, bio = ?, avatar = ?, fav_genres = ?
            WHERE email = ?
            """,
            (name, username, bio, avatar, json.dumps(fav_genres), email.strip().lower()),
        )
    return get_user(email)


def set_user_role(email: str, role: str) -> None:
    if role not in ("user", "admin"):
        return
    with _conn() as con:
        con.execute("UPDATE users SET role = ? WHERE email = ?", (role, email.strip().lower()))


def get_all_users() -> list[dict]:
    with _conn() as con:
        rows = con.execute(
            """
            SELECT u.*,
                   (SELECT COUNT(*) FROM watchlist w WHERE w.user_email = u.email) AS watchlist_count,
                   (SELECT COUNT(*) FROM search_history h WHERE h.user_email = u.email) AS search_count
            FROM users u
            ORDER BY u.last_login DESC
            """
        ).fetchall()
    return [_row_to_user(r) for r in rows]


# ── Watchlist / Favorites ─────────────────────────────────────────────────────
def get_watchlist(user_email: str) -> dict[str, dict]:
    with _conn() as con:
        rows = con.execute(
            "SELECT * FROM watchlist WHERE user_email = ? ORDER BY id DESC",
            (user_email.strip().lower(),),
        ).fetchall()
    out = {}
    for r in rows:
        d = dict(r)
        d["genres"] = json.loads(d.get("genres") or "[]")
        out[str(d["movie_id"])] = d
    return out


def add_to_watchlist(user_email: str, movie: dict) -> None:
    with _conn() as con:
        con.execute(
            """
            INSERT OR REPLACE INTO watchlist (user_email, movie_id, title, poster_url, rating, year, genres, added_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_email.strip().lower(),
                str(movie["movie_id"]),
                movie["title"],
                movie.get("poster_url", ""),
                float(movie.get("rating", 0.0)),
                int(movie.get("year", 2000)),
                json.dumps(movie.get("genres", [])),
                _now(),
            ),
        )


def remove_from_watchlist(user_email: str, movie_id: str) -> None:
    with _conn() as con:
        con.execute(
            "DELETE FROM watchlist WHERE user_email = ? AND movie_id = ?",
            (user_email.strip().lower(), str(movie_id)),
        )


def clear_watchlist(user_email: str) -> None:
    with _conn() as con:
        con.execute("DELETE FROM watchlist WHERE user_email = ?", (user_email.strip().lower(),))


def get_all_watchlists() -> list[dict]:
    with _conn() as con:
        rows = con.execute(
            """
            SELECT w.*, u.name AS user_name
            FROM watchlist w
            LEFT JOIN users u ON u.email = w.user_email
            ORDER BY w.id DESC
            """
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["genres"] = json.loads(d.get("genres") or "[]")
        out.append(d)
    return out


# ── Search History ────────────────────────────────────────────────────────────
def add_history(user_email: str, query: str, filters: dict, results: list[str]) -> None:
    with _conn() as con:
        con.execute(
            """
            INSERT INTO search_history (user_email, query, filters, results, timestamp)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                user_email.strip().lower(),
                query,
                json.dumps(filters),
                json.dumps(results),
                _now(),
            ),
        )


def get_history(user_email: str, limit: int = 50) -> list[dict]:
    with _conn() as con:
        rows = con.execute(
            "SELECT * FROM search_history WHERE user_email = ? ORDER BY id DESC LIMIT ?",
            (user_email.strip().lower(), limit),
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["filters"] = json.loads(d.get("filters") or "{}")
        d["results"] = json.loads(d.get("results") or "[]")
        out.append(d)
    return out


def clear_history(user_email: str) -> None:
    with _conn() as con:
        con.execute("DELETE FROM search_history WHERE user_email = ?", (user_email.strip().lower(),))


def get_all_history(limit: int = 200) -> list[dict]:
    with _conn() as con:
        rows = con.execute(
            """
            SELECT h.*, u.name AS user_name
            FROM search_history h
            LEFT JOIN users u ON u.email = h.user_email
            ORDER BY h.id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["filters"] = json.loads(d.get("filters") or "{}")
        d["results"] = json.loads(d.get("results") or "[]")
        out.append(d)
    return out
