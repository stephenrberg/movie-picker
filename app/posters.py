import json
import logging
import os

import httpx

from app import db

logger = logging.getLogger(__name__)

TMDB_SEARCH_URL = "https://api.themoviedb.org/3/search/movie"
TMDB_DETAILS_URL = "https://api.themoviedb.org/3/movie/{}"
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w342"


def _api_key():
    return os.environ.get("TMDB_API_KEY", "").strip()


def _search(api_key, title, year):
    params = {"api_key": api_key, "query": title, "include_adult": "false"}
    if year is not None:
        params["year"] = year
    response = httpx.get(TMDB_SEARCH_URL, params=params, timeout=10)
    response.raise_for_status()
    return response.json().get("results", [])


def _find_match(api_key, title, year):
    results = _search(api_key, title, year)
    if not results:
        # TMDB's release year can differ from Letterboxd's, so retry without the year filter.
        results = [
            result for result in _search(api_key, title, None)
            if str(result.get("release_date") or "").startswith(str(year))
        ]
    # Prefer a match with a poster, but keep the best match for its metadata even without one.
    return next((result for result in results if result.get("poster_path")), results[0] if results else None)


def _details(api_key, tmdb_id):
    response = httpx.get(
        TMDB_DETAILS_URL.format(tmdb_id),
        params={"api_key": api_key, "append_to_response": "credits"},
        timeout=10,
    )
    response.raise_for_status()
    data = response.json()
    director = next(
        (person["name"] for person in data.get("credits", {}).get("crew", []) if person.get("job") == "Director"),
        None,
    )
    return {
        "runtime": data.get("runtime") or None,
        "genres": [genre["name"] for genre in data.get("genres", [])],
        "director": director,
        "tmdb_rating": data.get("vote_average") or None,
        "tmdb_votes": data.get("vote_count") or None,
        "overview": data.get("overview") or None,
    }


def _lookup(api_key, title, year):
    match = _find_match(api_key, title, year)
    if match is None:
        return {}
    return {"poster_path": match.get("poster_path"), **_details(api_key, match["id"])}


def _cached(title, year):
    with db.connect() as connection:
        row = connection.execute(
            "SELECT data FROM tmdb_cache WHERE title = ? AND year = ?",
            (db.title_key(title, year)[0], year),
        ).fetchone()
    return None if row is None else json.loads(row["data"])


def _store(title, year, data):
    with db.connect() as connection:
        connection.execute(
            "INSERT OR REPLACE INTO tmdb_cache (title, year, data) VALUES (?, ?, ?)",
            (db.title_key(title, year)[0], year, json.dumps(data)),
        )


def _info(data):
    poster_path = data.get("poster_path")
    return {
        "poster_url": f"{TMDB_IMAGE_BASE}{poster_path}" if poster_path else None,
        "runtime": data.get("runtime"),
        "genres": data.get("genres", []),
        "director": data.get("director"),
        "tmdb_rating": data.get("tmdb_rating"),
        "tmdb_votes": data.get("tmdb_votes"),
        "overview": data.get("overview"),
    }


def movie_info(title, year):
    """Return TMDB details and synopsis for a film; empty values when unavailable.

    Results are cached in SQLite, including misses. Failed lookups are not cached so they can be retried.
    """
    api_key = _api_key()
    if not api_key:
        return _info({})
    data = _cached(title, year)
    if data is None or (data and "overview" not in data):
        try:
            fresh_data = _lookup(api_key, title, year)
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("TMDB lookup failed: %s", type(exc).__name__)
            return _info(data or {})
        if not fresh_data and data:
            fresh_data = {**data, "overview": None}
        data = fresh_data
        _store(title, year, data)
    return _info(data)
