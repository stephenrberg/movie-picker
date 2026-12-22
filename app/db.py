import csv
import io
import json
import os
import re
import sqlite3
import unicodedata
import zipfile
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

DB_PATH = Path(os.environ.get("MOVIE_PICKER_DB", "/app/data/movies.db"))
MAX_UNCOMPRESSED_BYTES = 50 * 1024 * 1024
FILES = {
    "watched": "watched.csv",
    "ratings": "ratings.csv",
    "watchlist": "watchlist.csv",
    "physical": "lists/physical-media-collection.csv",
}


class ImportErrorDetail(ValueError):
    pass


@contextmanager
def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=30)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def init_db():
    with connect() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS movies (
                id INTEGER PRIMARY KEY,
                title TEXT NOT NULL,
                year INTEGER,
                letterboxd_uri TEXT,
                watched INTEGER NOT NULL DEFAULT 0,
                rating REAL,
                watchlist INTEGER NOT NULL DEFAULT 0,
                physical INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS watch_later (
                letterboxd_uri TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                year INTEGER,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                added_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS tmdb_cache (
                title TEXT NOT NULL,
                year INTEGER NOT NULL,
                data TEXT NOT NULL,
                PRIMARY KEY (title, year)
            );
            -- TMDB franchise and director data is kept across ZIP re-imports; import_zip only replaces movies.
            CREATE TABLE IF NOT EXISTS tmdb_movies (
                tmdb_id INTEGER PRIMARY KEY,
                cache_key TEXT NOT NULL UNIQUE,
                title TEXT NOT NULL,
                year INTEGER,
                collection_id INTEGER,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS tmdb_collections (
                collection_id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                parts_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS tmdb_directors (
                person_id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                directed_movies_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS movie_directors (
                tmdb_id INTEGER NOT NULL,
                person_id INTEGER NOT NULL,
                PRIMARY KEY (tmdb_id, person_id)
            );
            CREATE TABLE IF NOT EXISTS omdb_cache (
                title TEXT NOT NULL,
                year INTEGER NOT NULL,
                data TEXT NOT NULL,
                PRIMARY KEY (title, year)
            );
            CREATE TABLE IF NOT EXISTS watchmode_cache (
                title TEXT NOT NULL,
                year INTEGER NOT NULL,
                data TEXT NOT NULL,
                PRIMARY KEY (title, year)
            );
            CREATE TABLE IF NOT EXISTS tmdb_movie_cache (
                tmdb_id INTEGER PRIMARY KEY,
                data TEXT NOT NULL,
                fetched_at TEXT NOT NULL
            );
            DROP TABLE IF EXISTS poster_cache;
            """
        )


def title_key(title, year):
    title = unicodedata.normalize("NFKC", title).casefold()
    return (re.sub(r"\s+", " ", title).strip(), year)


def clean_uri(value):
    value = value.strip()
    if not value:
        return None
    try:
        parts = urlsplit(value)
    except ValueError as exc:
        raise ImportErrorDetail("A Letterboxd URI is not a valid HTTP(S) URL.") from exc
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
        raise ImportErrorDetail("A Letterboxd URI is not a valid HTTP(S) URL.")
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path.rstrip("/"), "", ""))


def _find_member(archive, target):
    matches = [
        item for item in archive.infolist()
        if not item.is_dir()
        and (item.filename.lower() == target or item.filename.lower().endswith("/" + target))
    ]
    if len(matches) > 1:
        raise ImportErrorDetail(f"The ZIP contains multiple copies of {target}.")
    return matches[0] if matches else None


def _read_rows(archive, member, kind):
    if member.file_size > MAX_UNCOMPRESSED_BYTES:
        raise ImportErrorDetail(f"{member.filename} is too large.")
    try:
        text = archive.read(member).decode("utf-8-sig")
        reader = csv.reader(io.StringIO(text, newline=""), strict=True)
        header = None
        for row in reader:
            row = [cell.strip().lstrip("\ufeff") for cell in row]
            if kind == "physical":
                if row[:3] == ["Position", "Name", "Year"] or row[:2] == ["Name", "Year"]:
                    header = row
                    break
            else:
                header = row
                break
        required = {"Name", "Year"}
        if kind == "ratings":
            required.add("Rating")
        uri_columns = {"Letterboxd URI", "URL"} if kind == "physical" else {"Letterboxd URI"}
        if (header is None or not required.issubset(header)
                or not uri_columns.intersection(header) or len(header) != len(set(header))):
            raise ImportErrorDetail(f"{member.filename} has a missing or invalid CSV header.")
        rows = []
        for line in reader:
            if not line or not any(cell.strip() for cell in line):
                continue
            if len(line) != len(header):
                raise ImportErrorDetail(f"{member.filename} contains a malformed CSV row.")
            row = dict(zip(header, line))
            title = row["Name"].strip()
            if not title:
                raise ImportErrorDetail(f"{member.filename} contains a movie without a name.")
            year_text = row["Year"].strip()
            if year_text and (not year_text.isdigit() or not 1 <= int(year_text) <= 9999):
                raise ImportErrorDetail(f"{member.filename} contains an invalid year.")
            year = int(year_text) if year_text else None
            rating = None
            if kind == "ratings":
                try:
                    rating = float(row["Rating"])
                except ValueError as exc:
                    raise ImportErrorDetail(f"{member.filename} contains an invalid rating.") from exc
                if not 0.5 <= rating <= 5:
                    raise ImportErrorDetail(f"{member.filename} contains an invalid rating.")
            uri = row.get("Letterboxd URI", "").strip()
            if kind == "physical" and not uri:
                uri = row.get("URL", "")
            rows.append((title, year, clean_uri(uri), kind, rating))
        return rows
    except (UnicodeDecodeError, csv.Error, zipfile.BadZipFile, RuntimeError, NotImplementedError) as exc:
        raise ImportErrorDetail(f"Could not read {member.filename} as UTF-8 CSV.") from exc


def import_zip(content):
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            members = {kind: _find_member(archive, path) for kind, path in FILES.items()}
            if members["watched"] is None:
                raise ImportErrorDetail("The ZIP must contain watched.csv from a Letterboxd export.")
            if sum(member.file_size for member in members.values() if member) > MAX_UNCOMPRESSED_BYTES:
                raise ImportErrorDetail("The CSV files in this ZIP are too large.")
            rows = []
            counts = {}
            for kind, member in members.items():
                parsed = _read_rows(archive, member, kind) if member else []
                rows.extend(parsed)
                counts[kind] = len(parsed)
    except zipfile.BadZipFile as exc:
        raise ImportErrorDetail("The uploaded file is not a valid ZIP archive.") from exc

    movies = []
    by_uri = {}
    by_title = defaultdict(set)
    ambiguous_without_uri = {}

    def add_movie(title, year, uri):
        index = len(movies)
        movies.append({
            "title": title, "year": year, "letterboxd_uri": uri,
            "watched": 0, "rating": None, "watchlist": 0, "physical": 0,
        })
        return index

    def apply(index, row):
        title, year, uri, kind, rating = row
        movie = movies[index]
        if movie["year"] is None and year is not None:
            movie["year"] = year
        if kind == "ratings":
            movie["rating"] = rating
        else:
            movie[kind] = 1
        by_title[title_key(title, year)].add(index)

    # Resolve URI-bearing entries first so URI-less rows can join only unambiguous films.
    for row in rows:
        title, year, uri, _, _ = row
        if uri:
            if uri not in by_uri:
                by_uri[uri] = add_movie(title, year, uri)
            apply(by_uri[uri], row)
    for row in rows:
        title, year, uri, _, _ = row
        if not uri:
            key = title_key(title, year)
            matches = by_title[key]
            if len(matches) == 1:
                index = next(iter(matches))
            elif key in ambiguous_without_uri:
                index = ambiguous_without_uri[key]
            else:
                index = add_movie(title, year, None)
                ambiguous_without_uri[key] = index
            apply(index, row)

    imported_at = datetime.now(timezone.utc).isoformat()
    with connect() as connection:
        connection.execute("DELETE FROM movies")
        connection.executemany(
            """INSERT INTO movies
            (title, year, letterboxd_uri, watched, rating, watchlist, physical)
            VALUES (:title, :year, :letterboxd_uri, :watched, :rating, :watchlist, :physical)""",
            movies,
        )
        connection.execute(
            "INSERT OR REPLACE INTO metadata (key, value) VALUES ('last_imported', ?)",
            (imported_at,),
        )
        stats = get_stats(connection)
    return {
        "stats": stats,
        "summary": {
            "rows": counts,
            "missing_optional_files": [path for kind, path in FILES.items() if kind != "watched" and members[kind] is None],
            "last_imported": imported_at,
        },
    }


def get_stats(connection=None):
    if connection is None:
        with connect() as owned:
            return get_stats(owned)
    row = connection.execute(
        """SELECT COUNT(*) FILTER (WHERE watched = 1) AS total_watched,
        COUNT(*) FILTER (WHERE rating IS NOT NULL) AS total_rated,
        COUNT(*) FILTER (WHERE watchlist = 1) AS watchlist_count,
        COUNT(*) FILTER (WHERE physical = 1) AS physical_count,
        COUNT(*) FILTER (WHERE physical = 1 AND watched = 0) AS unwatched_physical_count
        FROM movies"""
    ).fetchone()
    imported = connection.execute("SELECT value FROM metadata WHERE key = 'last_imported'").fetchone()
    return {**dict(row), "last_imported": imported["value"] if imported else None}


def get_candidates(physical, watchlist, unwatched, min_year, max_year):
    conditions = ["year IS NOT NULL"]
    params = []
    if physical and watchlist:
        conditions.append("(physical = 1 OR watchlist = 1)")
    elif physical:
        conditions.append("physical = 1")
    elif watchlist:
        conditions.append("watchlist = 1")
    else:
        conditions.append("(physical = 1 OR watchlist = 1)")
    if unwatched:
        conditions.append("watched = 0")
    if min_year is not None:
        conditions.append("year >= ?")
        params.append(min_year)
    if max_year is not None:
        conditions.append("year <= ?")
        params.append(max_year)
    with connect() as connection:
        rows = connection.execute(
            "SELECT id, title, year, letterboxd_uri, watched, physical, watchlist FROM movies WHERE "
            + " AND ".join(conditions) + " ORDER BY title COLLATE NOCASE, year", params
        ).fetchall()
        return [dict(row) for row in rows]


def get_all_movies():
    with connect() as connection:
        rows = connection.execute(
            "SELECT title, year, letterboxd_uri, watched, physical, watchlist FROM movies WHERE year IS NOT NULL"
        ).fetchall()
        return [dict(row) for row in rows]


def get_rss_movies():
    with connect() as connection:
        rows = connection.execute(
            "SELECT id, title, year, letterboxd_uri, watched, rating, physical, watchlist "
            "FROM movies ORDER BY title COLLATE NOCASE, year"
        ).fetchall()
        return [dict(row) for row in rows]


def get_watched_history():
    with connect() as connection:
        rows = connection.execute("SELECT title, year FROM movies WHERE watched = 1").fetchall()
        return [dict(row) for row in rows]


def list_watch_later():
    with connect() as connection:
        rows = connection.execute(
            "SELECT letterboxd_uri, title, year, metadata_json, added_at FROM watch_later ORDER BY added_at DESC"
        ).fetchall()
    # Saved picks keep their details so the list renders without calling Gemini again.
    return [
        {**json.loads(row["metadata_json"]), "letterboxd_uri": row["letterboxd_uri"],
         "title": row["title"], "year": row["year"], "added_at": row["added_at"]}
        for row in rows
    ]


def toggle_watch_later(letterboxd_uri, title, year, metadata):
    """Remove the film if it is saved, otherwise save it. Returns True when the film is now saved."""
    with connect() as connection:
        if connection.execute("DELETE FROM watch_later WHERE letterboxd_uri = ?", (letterboxd_uri,)).rowcount:
            return False
        connection.execute(
            "INSERT INTO watch_later (letterboxd_uri, title, year, metadata_json, added_at) VALUES (?, ?, ?, ?, ?)",
            (letterboxd_uri, title, year, json.dumps(metadata, ensure_ascii=False),
             datetime.now(timezone.utc).isoformat()),
        )
        return True


def remove_watch_later(letterboxd_uri):
    with connect() as connection:
        connection.execute("DELETE FROM watch_later WHERE letterboxd_uri = ?", (letterboxd_uri,))


def get_taste():
    with connect() as connection:
        rows = connection.execute(
            "SELECT title, year, rating FROM movies WHERE rating IS NOT NULL "
            "ORDER BY rating DESC, title COLLATE NOCASE LIMIT 30"
        ).fetchall()
        return [dict(row) for row in rows]


def tmdb_cache_key(title, year):
    return f"{title_key(title, year)[0]}|{year}"


def get_tmdb_movie(cache_key):
    with connect() as connection:
        row = connection.execute(
            "SELECT tmdb_id, cache_key, title, year, collection_id, updated_at FROM tmdb_movies WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        if row is None:
            return None
        directors = connection.execute(
            "SELECT person_id FROM movie_directors WHERE tmdb_id = ? ORDER BY person_id", (row["tmdb_id"],)
        ).fetchall()
    return {**dict(row), "director_ids": [director["person_id"] for director in directors]}


def save_tmdb_movie(record):
    with connect() as connection:
        # A re-resolved title can point at a different TMDB id, so drop the stale row for that key first.
        connection.execute(
            "DELETE FROM tmdb_movies WHERE cache_key = ? AND tmdb_id != ?", (record["cache_key"], record["tmdb_id"])
        )
        connection.execute(
            """INSERT INTO tmdb_movies (tmdb_id, cache_key, title, year, collection_id, updated_at)
            VALUES (:tmdb_id, :cache_key, :title, :year, :collection_id, :updated_at)
            ON CONFLICT(tmdb_id) DO UPDATE SET cache_key = excluded.cache_key, title = excluded.title,
            year = excluded.year, collection_id = excluded.collection_id, updated_at = excluded.updated_at""",
            record,
        )
        connection.execute("DELETE FROM movie_directors WHERE tmdb_id = ?", (record["tmdb_id"],))
        connection.executemany(
            "INSERT INTO movie_directors (tmdb_id, person_id) VALUES (?, ?)",
            [(record["tmdb_id"], person_id) for person_id in record["director_ids"]],
        )


def get_tmdb_collection(collection_id):
    with connect() as connection:
        row = connection.execute(
            "SELECT collection_id, name, parts_json, updated_at FROM tmdb_collections WHERE collection_id = ?",
            (collection_id,),
        ).fetchone()
    if row is None:
        return None
    return {**dict(row), "parts": json.loads(row["parts_json"])}


def save_tmdb_collection(record):
    with connect() as connection:
        connection.execute(
            "INSERT OR REPLACE INTO tmdb_collections (collection_id, name, parts_json, updated_at) VALUES (?, ?, ?, ?)",
            (record["collection_id"], record["name"], json.dumps(record["parts"], ensure_ascii=False),
             record["updated_at"]),
        )


def get_tmdb_director(person_id):
    with connect() as connection:
        row = connection.execute(
            "SELECT person_id, name, directed_movies_json, updated_at FROM tmdb_directors WHERE person_id = ?",
            (person_id,),
        ).fetchone()
    if row is None:
        return None
    return {**dict(row), "films": json.loads(row["directed_movies_json"])}


def save_tmdb_director(record):
    with connect() as connection:
        connection.execute(
            "INSERT OR REPLACE INTO tmdb_directors (person_id, name, directed_movies_json, updated_at) "
            "VALUES (?, ?, ?, ?)",
            (record["person_id"], record["name"], json.dumps(record["films"], ensure_ascii=False),
             record["updated_at"]),
        )


def tmdb_cache_rows():
    """Return the cache timestamps needed to count fresh and expired TMDB records."""
    with connect() as connection:
        return {
            "movies": [dict(row) for row in connection.execute("SELECT cache_key, updated_at FROM tmdb_movies")],
            "collections": [row["updated_at"] for row in connection.execute("SELECT updated_at FROM tmdb_collections")],
            "directors": [row["updated_at"] for row in connection.execute("SELECT updated_at FROM tmdb_directors")],
            "missing_collections": [tuple(row) for row in connection.execute(
                "SELECT m.cache_key, m.collection_id FROM tmdb_movies m "
                "LEFT JOIN tmdb_collections c ON c.collection_id = m.collection_id "
                "WHERE m.collection_id IS NOT NULL AND c.collection_id IS NULL"
            )],
            "missing_directors": [tuple(row) for row in connection.execute(
                "SELECT m.cache_key, md.person_id FROM tmdb_movies m "
                "JOIN movie_directors md ON md.tmdb_id = m.tmdb_id "
                "LEFT JOIN tmdb_directors d ON d.person_id = md.person_id WHERE d.person_id IS NULL"
            )],
        }


def load_tmdb_gap_inputs():
    with connect() as connection:
        movie_ids = {
            row["cache_key"]: row["tmdb_id"]
            for row in connection.execute("SELECT cache_key, tmdb_id FROM tmdb_movies")
        }
        collections = [
            {"name": row["name"], "films": json.loads(row["parts_json"])}
            for row in connection.execute("SELECT name, parts_json FROM tmdb_collections")
        ]
        directors = [
            {"name": row["name"], "films": json.loads(row["directed_movies_json"])}
            for row in connection.execute("SELECT name, directed_movies_json FROM tmdb_directors")
        ]
    return {"movie_ids": movie_ids, "collections": collections, "directors": directors}


def load_franchise_inputs():
    with connect() as connection:
        movie_ids = {
            row["cache_key"]: row["tmdb_id"]
            for row in connection.execute("SELECT cache_key, tmdb_id FROM tmdb_movies")
        }
        collections = [
            {"collection_id": row["collection_id"], "name": row["name"], "parts": json.loads(row["parts_json"])}
            for row in connection.execute("SELECT collection_id, name, parts_json FROM tmdb_collections")
        ]
    return movie_ids, collections
