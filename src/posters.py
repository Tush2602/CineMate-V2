"""Local store of TMDB poster paths, so pages do not wait for the TMDB API.

Only the path is stored (e.g. "/abc.jpg"); browsers load the image from TMDB's CDN.
Build the store with: python src/fetch_posters.py
"""
import os
import sqlite3
import time
from contextlib import closing

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POSTER_DB = os.path.join(BASE_DIR, "data", "processed", "posters.db")
IMG_URL = "https://image.tmdb.org/t/p/w500"


def create_store():
    with closing(sqlite3.connect(POSTER_DB)) as conn, conn:
        conn.execute("CREATE TABLE IF NOT EXISTS posters "
                     "(tmdb_id INTEGER PRIMARY KEY, poster_path TEXT, fetched_at INTEGER NOT NULL)")


def lookup(tmdb_ids) -> dict:
    """{tmdb_id: poster URL, or None if the film has no poster}. Unknown films are left out."""
    ids = [int(i) for i in tmdb_ids]
    if not ids or not os.path.exists(POSTER_DB):
        return {}
    try:
        with closing(sqlite3.connect(POSTER_DB, timeout=5)) as conn:
            rows = conn.execute("SELECT tmdb_id, poster_path FROM posters "
                                f"WHERE tmdb_id IN ({','.join('?' * len(ids))})", ids).fetchall()
    except sqlite3.Error as e:
        print(f"[WARN] Poster store unavailable: {e}")
        return {}
    return {i: f"{IMG_URL}{path}" if path else None for i, path in rows}


def save(paths: dict):
    """Store {tmdb_id: poster_path or None}. Does nothing if the store has not been built."""
    if not paths or not os.path.exists(POSTER_DB):
        return
    now = int(time.time())
    try:
        with closing(sqlite3.connect(POSTER_DB, timeout=5)) as conn, conn:
            conn.executemany("INSERT OR REPLACE INTO posters VALUES (?, ?, ?)",
                             [(int(i), path, now) for i, path in paths.items()])
    except sqlite3.Error as e:
        print(f"[WARN] Could not save posters: {e}")
