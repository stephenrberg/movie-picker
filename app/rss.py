import logging
import os
import re
import threading
import xml.etree.ElementTree as ET
from collections import defaultdict

import httpx

from app import db

logger = logging.getLogger(__name__)
lock = threading.RLock()
_watched = {}
_NS = {"letterboxd": "https://letterboxd.com"}


def clear():
    with lock:
        _watched.clear()


def _entries(content):
    root = ET.fromstring(content)
    if root.tag != "rss" or root.find("channel") is None:
        raise ValueError("Invalid RSS feed")
    entries = []
    for item in root.findall("./channel/item"):
        title = item.findtext("letterboxd:filmTitle", default="", namespaces=_NS).strip()
        year_text = item.findtext("letterboxd:filmYear", default="", namespaces=_NS).strip()
        if not title or not year_text.isdigit() or not 1 <= int(year_text) <= 9999:
            continue
        rating_text = item.findtext("letterboxd:memberRating", default="", namespaces=_NS).strip()
        try:
            rating = float(rating_text) if rating_text else None
        except ValueError:
            rating = None
        if rating is not None and not 0.5 <= rating <= 5:
            rating = None
        uris = []
        for value in (item.findtext("letterboxd:filmUri", namespaces=_NS), item.findtext("link"), item.findtext("guid")):
            if value:
                try:
                    uri = db.clean_uri(value)
                except db.ImportErrorDetail:
                    continue
                if uri:
                    uris.append(uri)
        entries.append({
            "title": title, "year": int(year_text), "rating": rating,
            "watched_date": item.findtext("letterboxd:watchedDate", default="", namespaces=_NS).strip() or None,
            "letterboxd_uri": uris[0] if uris else None, "uris": uris,
        })
    return entries


def sync():
    username = os.environ.get("LETTERBOXD_USERNAME", "").strip()
    if not username:
        return {"status": "disabled", "synced_count": 0, "rss_films": [], "session_count": 0}
    if not re.fullmatch(r"[A-Za-z0-9_-]+", username):
        return {"status": "error", "error": "Invalid Letterboxd username.", "synced_count": 0, "rss_films": []}
    try:
        response = httpx.get(f"https://letterboxd.com/{username}/rss/", timeout=8, follow_redirects=True)
        response.raise_for_status()
        entries = _entries(response.content)
    except (httpx.HTTPError, ET.ParseError, ValueError) as exc:
        logger.warning("Letterboxd RSS sync failed: %s", exc)
        return {"status": "error", "error": "Could not sync Letterboxd RSS.", "synced_count": 0, "rss_films": []}

    with lock:
        movies = db.get_rss_movies()
        by_title = defaultdict(list)
        by_uri = {}
        for movie in movies:
            by_title[db.title_key(movie["title"], movie["year"])].append(movie)
            if movie["letterboxd_uri"]:
                by_uri[movie["letterboxd_uri"]] = movie
        newly_synced = []
        seen = set()
        for entry in entries:
            matches = by_title[db.title_key(entry["title"], entry["year"])]
            movie = matches[0] if len(matches) == 1 else next(
                (by_uri[uri] for uri in entry["uris"] if uri in by_uri), None
            )
            if movie and movie["watched"]:
                continue
            key = ("movie", movie["id"]) if movie else ("title", *db.title_key(entry["title"], entry["year"]))
            if key in seen:
                if _watched[key]["rating"] is None and entry["rating"] is not None:
                    _watched[key]["rating"] = entry["rating"]
                continue
            seen.add(key)
            film = {
                **entry, "in_physical_collection": bool(movie and movie["physical"]),
                "movie_id": movie["id"] if movie else None,
                "already_rated": bool(movie and movie["rating"] is not None),
            }
            if key not in _watched:
                newly_synced.append(film)
            elif film["rating"] is None:
                film["rating"] = _watched[key]["rating"]
            _watched[key] = film
        return {
            "status": "ok", "synced_count": len(newly_synced),
            "rss_films": [_public(film) for film in newly_synced], "session_count": len(_watched),
        }


def _public(film):
    return {key: film[key] for key in ("title", "year", "rating", "watched_date", "in_physical_collection")}


def stats():
    with lock:
        result = db.get_stats()
        result["total_watched"] += len(_watched)
        result["total_rated"] += sum(
            film["rating"] is not None and not film["already_rated"] for film in _watched.values()
        )
        result["unwatched_physical_count"] -= sum(film["in_physical_collection"] for film in _watched.values())
        return result


def overlay_movies(movies, include_external=True):
    by_id = {film["movie_id"]: film for film in _watched.values() if film["movie_id"] is not None}
    result = [
        {**movie, "watched": 1, "rss_watched": True,
         "rating": movie.get("rating") if movie.get("rating") is not None else by_id[movie["id"]]["rating"]}
        if movie["id"] in by_id else movie for movie in movies
    ]
    if include_external:
        result.extend({
            "id": None, "title": film["title"], "year": film["year"],
            "letterboxd_uri": film["letterboxd_uri"], "watched": 1, "physical": 0, "watchlist": 0,
            "rss_watched": True, "rating": film["rating"],
        } for film in _watched.values() if film["movie_id"] is None)
    return result
