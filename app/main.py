import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel, Field, field_validator, model_validator
from starlette.concurrency import run_in_threadpool

from app import db, omdb, posters, recommender, rss, watchmode

logger = logging.getLogger(__name__)
timing_logger = logging.getLogger("uvicorn.error")
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_WATCH_LATER_METADATA_BYTES = 20 * 1024
# Dropdown runtime (minutes) -> hard limit in minutes sent to Gemini and enforced against TMDB.
RUNTIME_LIMITS = {90: 105, 120: 130, 180: 185}


class _SkipHealthAccessLog(logging.Filter):
    # Container healthchecks poll /health every 30s; hide those access lines only.
    def filter(self, record: logging.LogRecord) -> bool:
        return '"GET /health ' not in record.getMessage()


logging.getLogger("uvicorn.access").addFilter(_SkipHealthAccessLog())


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    rss.clear()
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
    return rss.sync()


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
            return await run_in_threadpool(_import_movies, content)
        except db.ImportErrorDetail as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        await file.close()


def _import_movies(content):
    with rss.lock:
        result = db.import_zip(content)
        rss.clear()
        return result


@app.post("/api/recommend")
def recommend(request: RecommendationRequest):
    started = time.monotonic()
    unwatched = request.unwatched_only or request.mode == "Franchise Gap"
    # The dropdown shows the nominal length; the hard limit is a little looser so shorter films aren't dropped.
    max_runtime = RUNTIME_LIMITS.get(request.max_runtime)
    # With neither collection box ticked, picks can come from any film in the world.
    worldwide = None
    candidates = []
    with rss.lock:
        movies = rss.overlay_movies(db.get_rss_movies())
        if request.physical_only or request.watchlist_only:
            candidates = rss.overlay_movies(db.get_candidates(
                request.physical_only, request.watchlist_only, False, request.min_year, request.max_year,
            ), include_external=False)
            if unwatched:
                candidates = [movie for movie in candidates if not movie["watched"]]
        else:
            worldwide = {
                "owned": [movie for movie in movies if movie["year"] is not None],
                "exclude_watched": unwatched,
                "min_year": request.min_year,
                "max_year": request.max_year,
            }
            worldwide["excluded"] = [movie for movie in worldwide["owned"] if movie["watched"]] if unwatched else []
        watched_history = (
            [{"title": movie["title"], "year": movie["year"]} for movie in movies if movie["watched"]]
            if request.mode in ("Director Gap", "Franchise Gap") else None
        )
    try:
        result = recommender.recommend(
            candidates, db.get_taste(), request.prompt, request.mode, worldwide, max_runtime, watched_history,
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
