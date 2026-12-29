"""Collect the poster path of every film from TMDB into data/processed/posters.db.

Safe to stop and rerun: films fetched recently are skipped.
"""
import argparse
import asyncio
import os
import sqlite3
import sys
import time
from contextlib import closing

import aiohttp
import pandas as pd
from dotenv import load_dotenv

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.posters import BASE_DIR, POSTER_DB, create_store, save

CONCURRENCY = 20
BATCH_SIZE = 400


async def fetch_path(session, limit, api_key, tmdb_id):
    """Return (tmdb_id, found an answer, poster_path or None)."""
    async with limit:
        for attempt in range(4):
            try:
                async with session.get(f"https://api.themoviedb.org/3/movie/{tmdb_id}",
                                       params={"api_key": api_key}) as r:
                    if r.status == 200:
                        return tmdb_id, True, (await r.json()).get("poster_path")
                    if r.status == 404:      # removed from TMDB
                        return tmdb_id, True, None
                    if r.status == 401:
                        raise SystemExit("TMDB rejected TMDB_API_KEY")
                    wait = float(r.headers.get("Retry-After", 2 ** attempt))
            except (aiohttp.ClientError, asyncio.TimeoutError):
                wait = 2 ** attempt
            await asyncio.sleep(wait)
    return tmdb_id, False, None


async def fetch_all(ids, api_key):
    limit = asyncio.Semaphore(CONCURRENCY)
    failed, start = 0, time.time()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15),
                                     connector=aiohttp.TCPConnector(limit=CONCURRENCY)) as session:
        for i in range(0, len(ids), BATCH_SIZE):
            results = await asyncio.gather(*[fetch_path(session, limit, api_key, t)
                                             for t in ids[i:i + BATCH_SIZE]])
            save({t: path for t, ok, path in results if ok})
            failed += sum(not ok for _, ok, _ in results)
            print(f"{min(i + BATCH_SIZE, len(ids)):,}/{len(ids):,} films | "
                  f"{failed} failed | {time.time() - start:.0f}s", flush=True)
    if failed:
        print(f"{failed} films failed. Run the script again to retry them.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-age-days", type=int, default=150, help="Refetch entries older than this")
    parser.add_argument("--limit", type=int, help="Only fetch this many films")
    args = parser.parse_args()

    load_dotenv()
    api_key = os.getenv("TMDB_API_KEY")
    if not api_key:
        raise SystemExit("Set TMDB_API_KEY in .env first")

    create_store()
    movies = pd.read_parquet(os.path.join(BASE_DIR, "data", "processed", "movies_clean.parquet"),
                             columns=["tmdbId"])
    cutoff = int(time.time()) - args.max_age_days * 86400
    with closing(sqlite3.connect(POSTER_DB)) as conn:
        fresh = {i for (i,) in conn.execute("SELECT tmdb_id FROM posters WHERE fetched_at >= ?", (cutoff,))}
    ids = sorted({int(t) for t in movies["tmdbId"].dropna() if t > 0} - fresh)[:args.limit]
    print(f"{len(fresh):,} films already stored, {len(ids):,} to fetch")
    asyncio.run(fetch_all(ids, api_key))


if __name__ == "__main__":
    main()
