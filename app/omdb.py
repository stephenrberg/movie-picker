import json
import logging
import os

import httpx

from app import db

logger = logging.getLogger(__name__)

OMDB_URL = "https://www.omdbapi.com/"
EMPTY = {"rotten_tomatoes": None, "metascore": None, "imdb_rating": None}


def _api_key():
    return os.environ.get("OMDB_API_KEY", "").strip()


def _number(value):
    # OMDb reports missing values as "N/A" and percentages as "94%".
    try:
        return float(str(value).rstrip("%"))
    except (TypeError, ValueError):
        return None


def _fetch(api_key, title, year):
    response = httpx.get(
        OMDB_URL,
        params={"apikey": api_key, "t": title, "y": year, "type": "movie"},
        timeout=10,
    )
    response.raise_for_status()
    data = response.json()
    if data.get("Response") != "True":
        return {}
    ratings = {item.get("Source"): item.get("Value") for item in data.get("Ratings", [])}
    return {
        "rotten_tomatoes": _number(ratings.get("Rotten Tomatoes")),
        "metascore": _number(data.get("Metascore")),
        "imdb_rating": _number(data.get("imdbRating")),
    }


def _cached(title, year):
    with db.connect() as connection:
        row = connection.execute(
            "SELECT data FROM omdb_cache WHERE title = ? AND year = ?",
            (db.title_key(title, year)[0], year),
        ).fetchone()
    return None if row is None else json.loads(row["data"])


def _store(title, year, data):
    with db.connect() as connection:
        connection.execute(
            "INSERT OR REPLACE INTO omdb_cache (title, year, data) VALUES (?, ?, ?)",
            (db.title_key(title, year)[0], year, json.dumps(data)),
        )


def ratings(title, year):
    """Return Rotten Tomatoes, Metascore and IMDb ratings from OMDb; None values when unavailable.

    Results are cached in SQLite, including misses. Failed lookups are not cached so they can be retried.
    """
    api_key = _api_key()
    if not api_key:
        return dict(EMPTY)
    data = _cached(title, year)
    if data is None:
        try:
            data = _fetch(api_key, title, year)
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("OMDb lookup failed: %s", type(exc).__name__)
            return dict(EMPTY)
        _store(title, year, data)
    return {**EMPTY, **data}
