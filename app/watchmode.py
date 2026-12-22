import json
import logging
import os
from datetime import datetime, timedelta, timezone

import httpx

from app import db, watch_providers

logger = logging.getLogger(__name__)

WATCHMODE_URL = "https://api.watchmode.com/v1"
REGION = "AU"
EMPTY = {"where_to_watch": None}
# Streaming catalogues change often, so cached availability is refetched after this long.
CACHE_TTL = timedelta(days=14)


def _api_key():
    return os.environ.get("WATCHMODE_API_KEY", "").strip()


def _get(api_key, path, params):
    response = httpx.get(
        f"{WATCHMODE_URL}{path}",
        params=params,
        headers={"X-API-Key": api_key},
        timeout=10,
    )
    response.raise_for_status()
    return response.json()


def _fetch(api_key, title, year):
    # Two credits per title: one search for the Watchmode ID, then one sources request.
    search = _get(api_key, "/search/", {"search_field": "name", "search_value": title, "types": "movie"})
    match = next(
        (
            item for item in search.get("title_results", [])
            if item.get("type") == "movie" and item.get("year") == year
        ),
        None,
    )
    if match is None:
        return []
    sources = _get(api_key, f"/title/{match['id']}/sources/", {"regions": REGION})
    services = {}
    for source in sources:
        key = (source.get("name"), source.get("type"))
        services.setdefault(key, {"name": key[0], "type": key[1], "url": source.get("web_url")})
    return list(services.values())


def _cached(title, year):
    with db.connect() as connection:
        row = connection.execute(
            "SELECT data FROM watchmode_cache WHERE title = ? AND year = ?",
            (db.title_key(title, year)[0], year),
        ).fetchone()
    if row is None:
        return None
    entry = json.loads(row["data"])
    if not isinstance(entry, dict):
        return None  # Written before timestamps were stored; refetch.
    fetched_at = datetime.fromisoformat(entry["fetched_at"])
    if datetime.now(timezone.utc) - fetched_at > CACHE_TTL:
        return None
    return entry["services"]


def _store(title, year, data):
    entry = {"fetched_at": datetime.now(timezone.utc).isoformat(), "services": data}
    with db.connect() as connection:
        connection.execute(
            "INSERT OR REPLACE INTO watchmode_cache (title, year, data) VALUES (?, ?, ?)",
            (db.title_key(title, year)[0], year, json.dumps(entry)),
        )


def availability(title, year):
    """Return where the movie can be watched in Australia via Watchmode.

    Results are cached in SQLite, including films with no listing, because every uncached lookup spends credits.
    Failed lookups are not cached so they can be retried.
    """
    api_key = _api_key()
    if not api_key:
        return dict(EMPTY)
    services = _cached(title, year)
    if services is None:
        try:
            services = _fetch(api_key, title, year)
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("Watchmode lookup failed: %s", type(exc).__name__)
            return dict(EMPTY)
        _store(title, year, services)
    return {"where_to_watch": watch_providers.filter_providers(services)}
