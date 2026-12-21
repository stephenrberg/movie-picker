import asyncio
import logging
import os
import threading
from datetime import date, datetime, timedelta, timezone

import httpx

from . import db

logger = logging.getLogger(__name__)

API_BASE = "https://api.themoviedb.org/3"
MAX_CONCURRENCY = 6
REQUEST_DELAY = 0.08
MAX_RETRIES = 3
MAX_RETRY_WAIT = 30.0
DEFAULT_TTL_DAYS = 90
_sync_lock = threading.Lock()
_syncing = False
_pending_movies = {}
_sync_result = None
_sync_error = None
_generation = 0


class TmdbError(RuntimeError):
    pass


def api_key():
    return os.getenv("TMDB_API_KEY", "").strip()


def ttl_days():
    try:
        return max(0, int(os.getenv("TMDB_CACHE_TTL_DAYS", DEFAULT_TTL_DAYS)))
    except ValueError:
        return DEFAULT_TTL_DAYS


def _now():
    return datetime.now(timezone.utc)


def _iso(moment):
    return moment.isoformat(timespec="seconds")


def is_fresh(updated_at, now=None):
    try:
        stamp = datetime.fromisoformat(updated_at)
    except (TypeError, ValueError):
        return False
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return (now or _now()) - stamp < timedelta(days=ttl_days())


def _year(release_date):
    return int(release_date[:4]) if release_date and release_date[:4].isdigit() else None


def _film(item):
    release = item.get("release_date") or ""
    return {
        "tmdb_id": item["id"],
        "title": item.get("title") or "",
        "release_date": release,
        "year": _year(release),
        "poster_path": item.get("poster_path"),
    }


def _release_sort_key(film):
    return (film.get("release_date") or "9999-12-31", film.get("title") or "")


class TmdbClient:
    """Shared httpx client that caps concurrency, spaces requests, and retries on 429."""

    def __init__(self, key=None, transport=None):
        key = key or api_key()
        if not key:
            raise TmdbError("TMDB_API_KEY is not set")
        self._key = key
        self._semaphore = asyncio.Semaphore(MAX_CONCURRENCY)
        self._http = httpx.AsyncClient(base_url=API_BASE, timeout=20, transport=transport)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self._http.aclose()

    async def get(self, path, **params):
        params["api_key"] = self._key
        async with self._semaphore:
            for attempt in range(MAX_RETRIES + 1):
                await asyncio.sleep(REQUEST_DELAY)
                response = await self._http.get(path, params=params)
                if response.status_code == 429 and attempt < MAX_RETRIES:
                    wait = _retry_wait(response, attempt)
                    logger.warning("TMDB rate limited on %s; retrying in %.1fs", path, wait)
                    await asyncio.sleep(wait)
                    continue
                response.raise_for_status()
                return response.json()


def _retry_wait(response, attempt):
    try:
        return min(max(0.0, float(response.headers.get("Retry-After", ""))), MAX_RETRY_WAIT)
    except ValueError:
        return min(2.0 ** attempt, MAX_RETRY_WAIT)


def _pick_search_match(results, title, year):
    wanted = db.title_key(title, year)[0]
    exact = [r for r in results if (r.get("release_date") or "")[:4] == str(year)]
    for result in exact:
        if db.title_key(result.get("title") or "", year)[0] == wanted:
            return result
    # Letterboxd and TMDB sometimes disagree by a year on release dates.
    for result in results:
        release_year = _year(result.get("release_date") or "")
        if release_year is not None and abs(release_year - year) <= 1:
            if db.title_key(result.get("title") or "", year)[0] == wanted:
                return result
    return None


async def resolve_and_cache_movie(title, year, tmdb=None):
    if year is None or not title:
        return None
    key = db.tmdb_cache_key(title, year)
    cached = db.get_tmdb_movie(key)
    if cached and is_fresh(cached["updated_at"]):
        return cached
    if tmdb is None:
        async with TmdbClient() as client:
            return await resolve_and_cache_movie(title, year, client)

    search = await tmdb.get("search/movie", query=title, year=year)
    match = _pick_search_match(search.get("results", []), title, year)
    if match is None:
        return None
    details = await tmdb.get(f"movie/{match['id']}", append_to_response="credits")
    collection = details.get("belongs_to_collection") or {}
    crew = details.get("credits", {}).get("crew", [])
    record = {
        "tmdb_id": details["id"],
        "cache_key": key,
        "title": details.get("title") or title,
        "year": year,
        "collection_id": collection.get("id"),
        "updated_at": _iso(_now()),
        "director_ids": sorted({member["id"] for member in crew if member.get("job") == "Director"}),
    }
    db.save_tmdb_movie(record)
    return record


async def sync_collection(collection_id, tmdb=None):
    if not collection_id:
        return None
    cached = db.get_tmdb_collection(collection_id)
    if cached and is_fresh(cached["updated_at"]):
        return cached
    if tmdb is None:
        async with TmdbClient() as client:
            return await sync_collection(collection_id, client)

    data = await tmdb.get(f"collection/{collection_id}")
    parts = sorted((_film(p) for p in data.get("parts", []) if p.get("id")), key=_release_sort_key)
    record = {
        "collection_id": collection_id,
        "name": data.get("name") or "",
        "parts": parts,
        "updated_at": _iso(_now()),
    }
    db.save_tmdb_collection(record)
    return record


async def sync_director(person_id, tmdb=None):
    if not person_id:
        return None
    cached = db.get_tmdb_director(person_id)
    if cached and is_fresh(cached["updated_at"]):
        return cached
    if tmdb is None:
        async with TmdbClient() as client:
            return await sync_director(person_id, client)

    person = await tmdb.get(f"person/{person_id}")
    credits = await tmdb.get(f"person/{person_id}/movie_credits")
    today = date.today().isoformat()
    films = {}
    for item in credits.get("crew", []):
        release = item.get("release_date") or ""
        # Unreleased or rumoured films would be recommended as gaps, so leave them out.
        if item.get("job") != "Director" or item.get("adult") or not item.get("id"):
            continue
        if not release or release > today:
            continue
        films.setdefault(item["id"], _film(item))
    record = {
        "person_id": person_id,
        "name": person.get("name") or "",
        "films": sorted(films.values(), key=_release_sort_key),
        "updated_at": _iso(_now()),
    }
    db.save_tmdb_director(record)
    return record


async def _guarded(awaitable):
    """Return (ok, result); a failed TMDB request is logged and reported instead of raised."""
    try:
        return True, await awaitable
    except httpx.HTTPError as error:
        logger.warning("TMDB request failed: %s", error)
        return False, None


async def enrich_movies_batch(movies):
    """Resolve movies and sync their franchises and directors. Fresh cache rows make no network calls."""
    stats = {"checked": 0, "resolved": 0, "unmatched": 0, "failed": 0,
             "collections_synced": 0, "directors_synced": 0, "skipped": None}
    wanted = {}
    for movie in movies:
        if movie.get("year") is None or not movie.get("title"):
            continue
        wanted.setdefault(db.tmdb_cache_key(movie["title"], movie["year"]), movie)
    stats["checked"] = len(wanted)
    if not wanted:
        return stats
    if not api_key():
        stats["skipped"] = "TMDB_API_KEY is not set"
        return stats

    async with TmdbClient() as tmdb:
        outcomes = await asyncio.gather(
            *(_guarded(resolve_and_cache_movie(m["title"], m["year"], tmdb)) for m in wanted.values())
        )
        records = []
        for ok, record in outcomes:
            if not ok:
                stats["failed"] += 1
            elif record is None:
                stats["unmatched"] += 1
            else:
                stats["resolved"] += 1
                records.append(record)

        collection_ids = {r["collection_id"] for r in records if r.get("collection_id")}
        director_ids = {pid for r in records for pid in r.get("director_ids", [])}
        collections = await asyncio.gather(*(_guarded(sync_collection(cid, tmdb)) for cid in collection_ids))
        directors = await asyncio.gather(*(_guarded(sync_director(pid, tmdb)) for pid in director_ids))
        stats["collections_synced"] = sum(1 for ok, record in collections if ok and record)
        stats["directors_synced"] = sum(1 for ok, record in directors if ok and record)
        stats["failed"] += sum(1 for ok, _ in collections + directors if not ok)
    return stats


def start_sync(movies, queue_if_running=False):
    """Start one worker per process; queue automatic changes while it is running."""
    global _syncing, _sync_result, _sync_error
    if not api_key():
        return False
    with _sync_lock:
        if _syncing and not queue_if_running:
            return False
        for movie in movies:
            if movie.get("title") and movie.get("year") is not None:
                _pending_movies[db.tmdb_cache_key(movie["title"], movie["year"])] = movie
        if _syncing:
            return False
        _syncing = True
        _sync_result = None
        _sync_error = None
        try:
            threading.Thread(target=_run_sync, daemon=True, name="tmdb-sync").start()
        except RuntimeError:
            _syncing = False
            _pending_movies.clear()
            raise
        return True


def _run_sync():
    global _syncing, _sync_result, _sync_error, _generation
    try:
        while True:
            with _sync_lock:
                movies = list(_pending_movies.values())
                _pending_movies.clear()
            result = asyncio.run(enrich_movies_batch(movies))
            with _sync_lock:
                _generation += 1
                if _sync_result is None:
                    _sync_result = result
                else:
                    for key in ("checked", "resolved", "unmatched", "failed", "collections_synced", "directors_synced"):
                        _sync_result[key] += result[key]
                if not _pending_movies:
                    _syncing = False
                    return
    except Exception:
        logger.exception("TMDB background sync failed")
        with _sync_lock:
            _generation += 1
            _sync_error = "TMDB refresh failed. Check server logs and retry."
            _pending_movies.clear()
            _syncing = False


def generation():
    with _sync_lock:
        return _generation


def status(movies):
    now = _now()
    rows = db.tmdb_cache_rows()
    cached_keys = {row["cache_key"] for row in rows["movies"]}
    library_keys = {db.tmdb_cache_key(m["title"], m["year"]) for m in movies if m.get("year") is not None}
    expired = (
        sum(1 for row in rows["movies"] if not is_fresh(row["updated_at"], now))
        + sum(1 for ts in rows["collections"] if not is_fresh(ts, now))
        + sum(1 for ts in rows["directors"] if not is_fresh(ts, now))
    )
    missing_related = (
        len({collection_id for key, collection_id in rows["missing_collections"] if key in library_keys})
        + len({person_id for key, person_id in rows["missing_directors"] if key in library_keys})
    )
    with _sync_lock:
        syncing = _syncing
        sync_result = dict(_sync_result) if _sync_result else None
        sync_error = _sync_error
    return {
        "enabled": bool(api_key()),
        "movies_cached": len(rows["movies"]),
        "collections_cached": len(rows["collections"]),
        "directors_cached": len(rows["directors"]),
        "expired_count": expired,
        "pending_count": len(library_keys - cached_keys),
        "missing_related_count": missing_related,
        "ttl_days": ttl_days(),
        "syncing": syncing,
        "sync_result": sync_result,
        "sync_error": sync_error,
    }
