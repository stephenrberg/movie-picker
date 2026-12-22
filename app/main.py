import json
import logging
import re
import threading
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel, Field, field_validator, model_validator
from starlette.concurrency import run_in_threadpool

from app import db, omdb, posters, recommender, rss, tmdb_sync, watchmode

logger = logging.getLogger(__name__)
timing_logger = logging.getLogger("uvicorn.error")
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_WATCH_LATER_METADATA_BYTES = 20 * 1024
# Dropdown runtime (minutes) -> hard limit in minutes sent to Gemini and enforced against TMDB.
RUNTIME_LIMITS = {90: 105, 120: 130, 180: 185}
FRANCHISE_CACHE_TTL = 300
_franchise_lock = threading.Lock()
_franchise_cache = None


def _invalidate_franchises():
    global _franchise_cache
    with _franchise_lock:
        _franchise_cache = None


class _SkipHealthAccessLog(logging.Filter):
    # Container healthchecks poll /health every 30s; hide those access lines only.
    def filter(self, record: logging.LogRecord) -> bool:
        return '"GET /health ' not in record.getMessage()


logging.getLogger("uvicorn.access").addFilter(_SkipHealthAccessLog())


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    rss.clear()
    _invalidate_franchises()
    yield


app = FastAPI(title="Movie Picker", lifespan=lifespan)


class RecommendationRequest(BaseModel):
    prompt: str = Field(default="", max_length=2000)
    mode: Literal[
        "Mood / Vibe Pick", "Director Gap", "Franchise Gap",
        "Director / Franchise Gap", "Double Feature Pairing",
    ] = "Mood / Vibe Pick"
    physical_only: bool = False
    watchlist_only: bool = False
    unwatched_only: bool = True
    min_year: int | None = Field(default=None, ge=1, le=9999)
    max_year: int | None = Field(default=None, ge=1, le=9999)
    max_runtime: Literal[90, 120, 180] | None = None
    defer_details: bool = False

    @model_validator(mode="after")
    def check_years(self):
        if self.min_year is not None and self.max_year is not None and self.min_year > self.max_year:
            raise ValueError("Minimum year cannot exceed maximum year.")
        return self


class MovieDetailsRequest(BaseModel):
    title: str = Field(min_length=1, max_length=300)
    year: int = Field(ge=1, le=9999)
    source: Literal["Physical Collection", "Watchlist", "Both", "Watched", "External Suggestion"]
    max_runtime: Literal[90, 120, 180] | None = None


class WatchLaterRequest(BaseModel):
    letterboxd_uri: str = Field(min_length=1, max_length=500)
    title: str = Field(min_length=1, max_length=300)
    year: int | None = Field(default=None, ge=1, le=9999)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("metadata")
    @classmethod
    def check_metadata_size(cls, value):
        if len(json.dumps(value, ensure_ascii=False)) > MAX_WATCH_LATER_METADATA_BYTES:
            raise ValueError("Movie details are too large to save.")
        return value


def _watch_later_uri(value):
    try:
        uri = db.clean_uri(value)
    except db.ImportErrorDetail as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if uri is None:
        raise HTTPException(status_code=400, detail="A Letterboxd URI is required.")
    return uri


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(Path(__file__).parent / "templates" / "index.html")


@app.get("/favicon.svg", include_in_schema=False)
def favicon():
    return FileResponse(Path(__file__).parent / "static" / "favicon.svg", media_type="image/svg+xml")


@app.get("/favicon.ico", include_in_schema=False)
def favicon_ico():
    # Browsers request /favicon.ico by default; point them at the SVG instead.
    return RedirectResponse("/favicon.svg", status_code=301)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/api/stats")
def stats():
    return rss.stats()


@app.post("/api/sync-rss")
def sync_rss():
    result = rss.sync()
    _invalidate_franchises()
    # Only films newly synced from RSS are enriched; the batch skips anything already cached and fresh.
    new_films = [{"title": film["title"], "year": film["year"]} for film in result.get("rss_films", [])]
    if new_films:
        tmdb_sync.start_sync(new_films, queue_if_running=True)
    return result


@app.get("/api/tmdb-status")
def tmdb_status():
    with rss.lock:
        movies = rss.overlay_movies(db.get_rss_movies())
    return tmdb_sync.status(movies)


@app.post("/api/sync-tmdb", status_code=202)
def sync_tmdb():
    if not tmdb_sync.api_key():
        raise HTTPException(status_code=400, detail="Set TMDB_API_KEY in .env before syncing TMDB data.")
    with rss.lock:
        movies = rss.overlay_movies(db.get_rss_movies())
    started = tmdb_sync.start_sync(movies, queue_if_running=True)
    return {"started": started, **tmdb_sync.status(movies)}


@app.get("/api/watch-later")
def watch_later():
    return {"items": db.list_watch_later()}


@app.post("/api/watch-later")
def toggle_watch_later(request: WatchLaterRequest):
    uri = _watch_later_uri(request.letterboxd_uri)
    saved = db.toggle_watch_later(uri, request.title, request.year, request.metadata)
    return {"saved": saved, "letterboxd_uri": uri}


@app.delete("/api/watch-later/{letterboxd_uri:path}")
def remove_watch_later(letterboxd_uri: str):
    db.remove_watch_later(_watch_later_uri(letterboxd_uri))
    return {"saved": False}


@app.post("/api/import")
async def import_movies(file: Annotated[UploadFile, File()]):
    try:
        if not file.filename or not file.filename.lower().endswith(".zip"):
            raise HTTPException(status_code=400, detail="Choose a Letterboxd ZIP file.")
        content = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="ZIP upload exceeds the 20 MB limit.")
        try:
            result = await run_in_threadpool(_import_movies, content)
        except db.ImportErrorDetail as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        tmdb_sync.start_sync(db.get_all_movies(), queue_if_running=True)
        return result
    finally:
        await file.close()


def _import_movies(content):
    with rss.lock:
        result = db.import_zip(content)
        rss.clear()
        _invalidate_franchises()
        return result


def _franchise_title(title):
    title = db.title_key(title, None)[0]
    title = re.sub(r"[^\w]+", " ", title)
    title = re.sub(r"\bpart\s+(?=(?:\d+|[ivxlcdm]+)\b)", "", title)
    return " ".join(title.split())


def _franchise_movie_matches(movies, movie_ids, collections):
    by_id = defaultdict(list)
    parts_by_title = defaultdict(dict)
    for collection in collections:
        for part in collection["parts"]:
            if part.get("year") is not None:
                parts_by_title[_franchise_title(part["title"])][part["tmdb_id"]] = part

    candidates = defaultdict(list)
    for movie in movies:
        if movie["year"] is None:
            continue
        tmdb_id = movie_ids.get(db.tmdb_cache_key(movie["title"], movie["year"]))
        if tmdb_id is not None:
            by_id[tmdb_id].append(movie)
            continue
        title = _franchise_title(movie["title"])
        choices = []
        for part in parts_by_title[title].values():
            difference = abs(movie["year"] - part["year"])
            if difference <= 2:
                score = (difference, db.title_key(movie["title"], None) != db.title_key(part["title"], None))
                choices.append((score, part["tmdb_id"]))
        if choices:
            best_score = min(score for score, _ in choices)
            best_ids = [part_id for score, part_id in choices if score == best_score]
            if len(best_ids) == 1:
                candidates[best_ids[0]].append((best_score, movie))

    for part_id, options in candidates.items():
        best_score = min(score for score, _ in options)
        best_movies = [movie for score, movie in options if score == best_score]
        if len(best_movies) == 1 and (part_id not in by_id or best_score == (0, False)):
            by_id[part_id].extend(best_movies)
    return by_id


def _letterboxd_url(tmdb_id, matches):
    # Letterboxd redirects /tmdb/{id}/ to the exact film page, so it works when no imported URI is known.
    uri = next((movie["letterboxd_uri"] for movie in matches if movie.get("letterboxd_uri")), None)
    return uri or f"https://letterboxd.com/tmdb/{tmdb_id}/"


def _pick_source(matches):
    if not matches:
        return "External Suggestion"
    physical = any(movie["physical"] for movie in matches)
    watchlist = any(movie["watchlist"] for movie in matches)
    if physical and watchlist:
        return "Both"
    if physical:
        return "Physical Collection"
    if watchlist:
        return "Watchlist"
    return "Watched" if any(movie["watched"] for movie in matches) else "External Suggestion"


def _build_franchises():
    movies = rss.overlay_movies(db.get_rss_movies())
    movie_ids, collections = db.load_franchise_inputs()
    by_id = _franchise_movie_matches(movies, movie_ids, collections)
    today = date.today().isoformat()
    franchises = []
    for collection in collections:
        parts = []
        released = sorted(
            (part for part in collection["parts"] if part.get("release_date") and part["release_date"] <= today),
            key=lambda part: (part["release_date"], part.get("title", "")),
        )
        for part in released:
            matches = by_id.get(part["tmdb_id"], [])
            rating = next((movie.get("rating") for movie in matches if movie.get("rating") is not None), None)
            parts.append({
                **part,
                "owned": any(movie["physical"] for movie in matches),
                "watched": any(movie["watched"] for movie in matches),
                "rss_watched": any(movie.get("rss_watched", False) for movie in matches),
                "rating": rating,
                "poster_url": f"{posters.TMDB_IMAGE_BASE}{part['poster_path']}" if part.get("poster_path") else None,
                "letterboxd_url": _letterboxd_url(part["tmdb_id"], matches),
            })
        owned = sum(part["owned"] for part in parts)
        if not owned:
            continue
        watched = sum(part["watched"] for part in parts)
        owned_watched = sum(part["owned"] and part["watched"] for part in parts)
        total = len(parts)
        status = "finished" if watched == total else "in_progress" if watched else "unstarted"
        franchises.append({
            "collection_id": collection["collection_id"], "name": collection["name"], "parts": parts,
            "total_in_franchise": total, "owned_count": owned, "watched_count": watched,
            "owned_watched_count": owned_watched, "status": status,
            "full_finished": watched == total, "owned_finished": owned_watched == owned,
        })
    order = {"in_progress": 0, "finished": 1, "unstarted": 2}
    franchises.sort(key=lambda item: (
        order[item["status"]], -item["watched_count"] / item["total_in_franchise"], item["name"].casefold()
    ))
    counts = {"all": len(franchises), **{
        status: sum(item["status"] == status for item in franchises)
        for status in ("in_progress", "finished", "unstarted")
    }}
    return {"franchises": franchises, "counts": counts}


def _franchise_snapshot():
    global _franchise_cache
    with rss.lock:
        generation = tmdb_sync.generation()
        with _franchise_lock:
            if (_franchise_cache is None or _franchise_cache[0] != generation
                    or time.monotonic() - _franchise_cache[1] >= FRANCHISE_CACHE_TTL):
                _franchise_cache = (generation, time.monotonic(), _build_franchises())
            return _franchise_cache[2]


@app.get("/api/franchises")
def franchises(status: Literal["all", "in_progress", "finished", "unstarted"] = "all"):
    result = _franchise_snapshot()
    return {
        "counts": result["counts"],
        "franchises": [item for item in result["franchises"] if status == "all" or item["status"] == status],
    }


@app.get("/api/movie/by-tmdb/{tmdb_id}")
def movie_by_tmdb(tmdb_id: int, collection_id: int | None = None):
    """Return one film as a Picker card without calling Gemini.

    With collection_id, the film must be the next unwatched part of that franchise in release order.
    """
    if not tmdb_sync.api_key():
        raise HTTPException(status_code=400, detail="Set TMDB_API_KEY in .env before looking up films.")
    label = "Direct pick"
    why_it_fits = "Picked directly from TMDB and your Letterboxd data."
    note = None
    if collection_id is not None:
        franchise = next(
            (item for item in _franchise_snapshot()["franchises"] if item["collection_id"] == collection_id), None,
        )
        if franchise is None:
            raise HTTPException(status_code=404, detail="Franchise not found.")
        next_part = next((part for part in franchise["parts"] if not part["watched"]), None)
        if next_part is None:
            raise HTTPException(status_code=404, detail="Every released film in this franchise is already watched.")
        if next_part["tmdb_id"] != tmdb_id:
            raise HTTPException(status_code=409, detail="That film is not the next unwatched film in this franchise.")
        label = "Next in franchise"
        why_it_fits = "Next unwatched film in release order."
        note = (
            f"{franchise['name']} — {franchise['watched_count']}/{franchise['total_in_franchise']} watched"
            " · Next up in release order"
        )
    with rss.lock:
        movies = rss.overlay_movies(db.get_rss_movies())
        movie_ids, collections = db.load_franchise_inputs()
    matches = _franchise_movie_matches(movies, movie_ids, collections).get(tmdb_id, [])
    try:
        details = posters.movie_by_tmdb_id(tmdb_id)
    except posters.TmdbError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    card = {
        **details,
        "source": _pick_source(matches),
        "why_it_fits": why_it_fits,
        "gap_or_pairing_note": note,
        "letterboxd_uri": _letterboxd_url(tmdb_id, matches),
    }
    if details["year"] is not None:
        card.update(omdb.ratings(details["title"], details["year"]))
    return {"label": label, "picks": [card]}


@app.post("/api/recommend")
def recommend(request: RecommendationRequest):
    started = time.monotonic()
    gap_mode = request.mode == recommender.GAP_MODE
    franchise_mode = request.mode == "Franchise Gap"
    unwatched = request.unwatched_only or franchise_mode or gap_mode
    # The dropdown shows the nominal length; the hard limit is a little looser so shorter films aren't dropped.
    max_runtime = RUNTIME_LIMITS.get(request.max_runtime)
    # With neither collection box ticked, picks can come from any film in the world.
    worldwide = None
    candidates = []
    scope = None
    gaps = None
    with rss.lock:
        movies = rss.overlay_movies(db.get_rss_movies())
        if request.physical_only or request.watchlist_only:
            scope = rss.overlay_movies(db.get_candidates(
                request.physical_only, request.watchlist_only, False, request.min_year, request.max_year,
            ), include_external=False)
            candidates = [movie for movie in scope if not movie["watched"]] if unwatched else scope
        else:
            worldwide = {
                "owned": [movie for movie in movies if movie["year"] is not None],
                "exclude_watched": unwatched,
                "min_year": request.min_year,
                "max_year": request.max_year,
            }
            worldwide["excluded"] = [movie for movie in worldwide["owned"] if movie["watched"]] if unwatched else []
        if gap_mode:
            # Physical or watchlist scope limits suggested missing films to that scope; otherwise any film qualifies.
            gaps = recommender.build_gap_report(movies, db.load_tmdb_gap_inputs(), scope_movies=scope)
        if franchise_mode:
            franchise_candidates = recommender.build_franchise_candidates(
                movies, db.load_tmdb_gap_inputs(),
                scope_movies=candidates if scope is not None else None,
                min_year=request.min_year, max_year=request.max_year,
            )
            gaps = {"franchise_candidates": franchise_candidates}
        watched_history = (
            [{"title": movie["title"], "year": movie["year"]} for movie in movies if movie["watched"]]
            if request.mode == "Director Gap" else None
        )
    try:
        result = recommender.recommend(
            candidates, db.get_taste(), request.prompt, request.mode, worldwide, max_runtime, watched_history, gaps,
        )
    except recommender.RecommendationError as exc:
        timing_logger.info("Recommendation failed after %.2fs", time.monotonic() - started)
        logger.warning("Recommendation failed: %s", exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    timing_logger.info(
        "Recommendation generated in %.2fs; candidates=%d watched_history=%d picks=%d",
        time.monotonic() - started, len(candidates), len(watched_history or []), len(result["picks"]),
    )
    if request.defer_details:
        return result
    picks = []
    for pick in result["picks"]:
        details = _movie_details(pick["title"], pick["year"], pick["source"], max_runtime)
        if not details["within_runtime"]:
            continue
        pick.update(details["metadata"])
        picks.append(pick)
    result["picks"] = picks
    return result


def _movie_details(title, year, source, max_runtime):
    started = time.monotonic()
    metadata = posters.movie_info(title, year)
    within_runtime = not (max_runtime and metadata.get("runtime") and metadata["runtime"] > max_runtime)
    if within_runtime:
        metadata.update(omdb.ratings(title, year))
        if source not in ("Physical Collection", "Both"):
            metadata.update(watchmode.availability(title, year))
    timing_logger.info("Movie details completed in %.2fs", time.monotonic() - started)
    return {"metadata": metadata, "within_runtime": within_runtime}


@app.post("/api/movie-details")
def movie_details(request: MovieDetailsRequest):
    return _movie_details(request.title, request.year, request.source, RUNTIME_LIMITS.get(request.max_runtime))
