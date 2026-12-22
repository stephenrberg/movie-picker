import asyncio
import csv
import io
import json
import os
import tempfile
import threading
import time
import unittest
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import quote

import httpx
from fastapi.testclient import TestClient
from google.genai import _api_client, errors

from app import db, omdb, posters, recommender, rss, tmdb_sync, watch_providers, watchmode
from app.main import app


def csv_text(header, rows):
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(header)
    writer.writerows(rows)
    return output.getvalue()


def export_zip(files):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return output.getvalue()


HEADER = ["Name", "Year", "Letterboxd URI"]
FILMS = [
    ["Alpha", "1980", "https://boxd.it/a"],
    ["Beta", "1985", "https://boxd.it/b"],
    ["Gamma", "1990", "https://boxd.it/c"],
    ["Delta", "2000", "https://boxd.it/d"],
]


def sample_export():
    return export_zip({
        "watched.csv": csv_text(HEADER, [FILMS[0]]),
        "ratings.csv": csv_text(HEADER + ["Rating"], [FILMS[0] + ["5"]]),
        "watchlist.csv": csv_text(HEADER, [FILMS[1], FILMS[2]]),
        "lists/physical-media-collection.csv": (
            "Name,My collection\nDescription,Owned\n\n"
            + csv_text(["Position"] + HEADER, [["1"] + FILMS[0], ["2", " beta ", "1985", ""], ["3"] + FILMS[3]])
        ),
    })


def model_response(candidates):
    return SimpleNamespace(text=json.dumps({
        "picks": [
            {"title": film["title"], "year": film["year"], "source": "External Suggestion",
             "why_it_fits": "A good fit.", "gap_or_pairing_note": "", "letterboxd_uri": film["letterboxd_uri"]}
            for film in candidates[:3]
        ]
    }))


def collection_response(ids=(1, 2, 3)):
    return SimpleNamespace(text=json.dumps({
        "picks": [{"candidate_id": i, "why_it_fits": "A good fit."} for i in ids]
    }))


def franchise_response(franchise_ids=(), movie_ids=()):
    return SimpleNamespace(text=json.dumps({
        "franchise_picks": [{"candidate_id": i, "why_it_fits": "A good fit."} for i in franchise_ids],
        "movie_picks": [{"candidate_id": i, "why_it_fits": "A good fit."} for i in movie_ids],
    }))


class AppTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db_path = patch.object(db, "DB_PATH", Path(self.temp.name) / "movies.db")
        self.db_path.start()
        self.client = TestClient(app)
        self.client.__enter__()
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(self.db_path.stop)
        self.addCleanup(self.client.__exit__, None, None, None)

    def import_sample(self):
        response = self.client.post("/api/import", files={"file": ("export.zip", sample_export(), "application/zip")})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def seed_franchise_gaps(self, include_next_on_shelf=True):
        films = [
            ["Friday the 13th", "1980", "https://boxd.it/friday1"],
            ["Friday the 13th Part 2", "1981", "https://boxd.it/friday2"],
            ["Friday the 13th: The Final Chapter", "1984", "https://boxd.it/friday4"],
            ["Friday the 13th: A New Beginning", "1985", "https://boxd.it/friday5"],
            ["Friday the 13th Part VI", "1986", "https://boxd.it/friday6"],
            ["Another Franchise", "1990", "https://boxd.it/other1"],
            ["Another Franchise 2", "1991", "https://boxd.it/other2"],
        ]
        shelf = [film for i, film in enumerate(films) if include_next_on_shelf or i != 2]
        shelf.append(["Spooky Standalone", "1992", "https://boxd.it/spooky"])
        archive = export_zip({
            "watched.csv": csv_text(HEADER, [films[i] for i in (0, 1, 3, 5)]),
            "lists/physical-media-collection.csv": csv_text(HEADER, shelf),
        })
        response = self.client.post("/api/import", files={"file": ("export.zip", archive, "application/zip")})
        self.assertEqual(response.status_code, 200, response.text)
        stamp = tmdb_sync._iso(tmdb_sync._now())
        parts = []
        for i, (title, year, _) in enumerate(films, 1):
            db.save_tmdb_movie({"tmdb_id": i, "cache_key": db.tmdb_cache_key(title, int(year)),
                                "title": title, "year": int(year), "collection_id": 10 if i <= 5 else 20,
                                "updated_at": stamp, "director_ids": []})
            parts.append({"tmdb_id": i, "title": title, "year": int(year),
                          "release_date": f"{year}-01-01", "poster_path": None})
        db.save_tmdb_collection({"collection_id": 10, "name": "Friday the 13th Collection",
                                 "parts": parts[:5], "updated_at": stamp})
        db.save_tmdb_collection({"collection_id": 20, "name": "Another Franchise Collection",
                                 "parts": parts[5:], "updated_at": stamp})

    def test_franchises_combine_import_rss_and_released_parts(self):
        self.import_sample()
        stamp = tmdb_sync._iso(tmdb_sync._now())
        db.save_tmdb_movie({
            "tmdb_id": 1, "cache_key": db.tmdb_cache_key("Alpha", 1980), "title": "Alpha alternate",
            "year": 1980, "collection_id": 10, "updated_at": stamp, "director_ids": [],
        })
        def part(id, title, year, release=None):
            return {"tmdb_id": id, "title": title, "year": year,
                    "release_date": release if release is not None else f"{year}-01-01", "poster_path": None}
        db.save_tmdb_collection({"collection_id": 10, "name": "Alpha Collection", "updated_at": stamp, "parts": [
            part(4, "Missing", 2001), part(9, "External", 1995), part(3, "Gamma", 1990), part(2, "Beta", 1985),
            part(1, "Alpha alternate", 1981), part(5, "Future", 2999), part(6, "Unknown", 2000, ""),
        ]})
        db.save_tmdb_collection({"collection_id": 20, "name": "Delta Collection", "updated_at": stamp,
                                 "parts": [part(7, "Delta", 2000)]})
        db.save_tmdb_collection({"collection_id": 30, "name": "Unowned", "updated_at": stamp,
                                 "parts": [part(3, "Gamma", 1990)]})
        db.save_tmdb_collection({"collection_id": 40, "name": "Finished Collection", "updated_at": stamp,
                                 "parts": [part(1, "Alpha alternate", 1981)]})
        feed = b"""<rss xmlns:letterboxd="https://letterboxd.com"><channel>
          <item><letterboxd:filmTitle>Beta</letterboxd:filmTitle><letterboxd:filmYear>1985</letterboxd:filmYear><letterboxd:memberRating>4</letterboxd:memberRating></item>
          <item><letterboxd:filmTitle>Gamma</letterboxd:filmTitle><letterboxd:filmYear>1990</letterboxd:filmYear><letterboxd:memberRating>3</letterboxd:memberRating></item>
          <item><letterboxd:filmTitle>External</letterboxd:filmTitle><letterboxd:filmYear>1995</letterboxd:filmYear><letterboxd:memberRating>4.5</letterboxd:memberRating></item>
          </channel></rss>"""
        response = httpx.Response(200, content=feed, request=httpx.Request("GET", "https://letterboxd.com/test/rss/"))
        with patch.dict(os.environ, {"LETTERBOXD_USERNAME": "test"}), patch.object(rss.httpx, "get", return_value=response):
            self.client.post("/api/sync-rss")
        data = self.client.get("/api/franchises").json()
        self.assertEqual(data["counts"], {"all": 3, "in_progress": 1, "finished": 1, "unstarted": 1})
        alpha, finished, delta = data["franchises"]
        self.assertEqual((alpha["name"], alpha["total_in_franchise"], alpha["owned_count"],
                          alpha["watched_count"], alpha["owned_watched_count"], alpha["status"]),
                         ("Alpha Collection", 5, 2, 4, 2, "in_progress"))
        self.assertTrue(alpha["owned_finished"])
        self.assertFalse(alpha["full_finished"])
        self.assertEqual([film["title"] for film in alpha["parts"]], ["Alpha alternate", "Beta", "Gamma", "External", "Missing"])
        self.assertEqual([(film["owned"], film["watched"], film["rating"], film["rss_watched"])
                          for film in alpha["parts"]],
                         [(True, True, 5, False), (True, True, 4, True),
                          (False, True, 3, True), (False, True, 4.5, True), (False, False, None, False)])
        self.assertEqual(finished["status"], "finished")
        self.assertEqual(delta["status"], "unstarted")
        filtered = self.client.get("/api/franchises?status=unstarted").json()
        self.assertEqual(filtered["counts"], data["counts"])
        self.assertEqual([item["name"] for item in filtered["franchises"]], ["Delta Collection"])
        self.assertEqual(self.client.get("/api/franchises?status=invalid").status_code, 422)

    def test_franchise_parts_link_to_imported_letterboxd_uri_or_tmdb_redirect(self):
        self.seed_franchise_gaps(include_next_on_shelf=False)
        franchise = next(item for item in self.client.get("/api/franchises").json()["franchises"]
                         if item["name"] == "Friday the 13th Collection")
        urls = {part["tmdb_id"]: part["letterboxd_url"] for part in franchise["parts"]}
        self.assertEqual(urls[1], "https://boxd.it/friday1")
        self.assertEqual(urls[3], "https://letterboxd.com/tmdb/3/")

    def test_pick_next_in_franchise_returns_next_unwatched_film_without_gemini(self):
        self.seed_franchise_gaps(include_next_on_shelf=False)
        details = {
            "title": "Friday the 13th: The Final Chapter", "year": 1984, "poster_url": None, "runtime": 91,
            "genres": ["Horror"], "director": "Danny Steinmann", "tmdb_rating": 5.5, "tmdb_votes": 100,
            "overview": "Jason returns.", "where_to_watch": [{"name": "Stan", "type": "sub", "url": None}],
        }
        with patch.object(tmdb_sync, "api_key", return_value="key"), \
                patch.object(posters, "movie_by_tmdb_id", return_value=details) as by_id, \
                patch.object(omdb, "ratings", return_value={"rotten_tomatoes": 40, "metascore": None}), \
                patch.object(recommender, "recommend") as gemini:
            data = self.client.get("/api/movie/by-tmdb/3?collection_id=10").json()
            mismatch = self.client.get("/api/movie/by-tmdb/4?collection_id=10")
        gemini.assert_not_called()
        by_id.assert_called_with(3)
        self.assertEqual(data["label"], "Next in franchise")
        card = data["picks"][0]
        self.assertEqual(card["gap_or_pairing_note"],
                         "Friday the 13th Collection — 3/5 watched · Next up in release order")
        self.assertEqual(card["letterboxd_uri"], "https://letterboxd.com/tmdb/3/")
        self.assertEqual((card["title"], card["year"], card["rotten_tomatoes"], card["where_to_watch"][0]["name"]),
                         ("Friday the 13th: The Final Chapter", 1984, 40, "Stan"))
        self.assertEqual(mismatch.status_code, 409)

    def test_tmdb_movie_by_id_maps_au_watch_providers_and_caches_them(self):
        url_base = "https://api.themoviedb.org/3/movie/9"
        responses = {
            url_base: {"title": "Nine", "release_date": "1984-05-01", "poster_path": "/p.jpg", "runtime": 99,
                       "genres": [{"name": "Drama"}], "credits": {"crew": []}, "vote_average": 7,
                       "vote_count": 10, "overview": "Overview."},
            f"{url_base}/watch/providers": {"results": {"AU": {
                "link": "https://www.themoviedb.org/movie/9/watch?locale=AU",
                "flatrate": [{"provider_name": "Stan"}], "rent": [{"provider_name": "Apple"}],
            }}},
        }
        calls = []

        def fake_get(url, **kwargs):
            calls.append(url)
            return httpx.Response(200, json=responses[url], request=httpx.Request("GET", url))

        with patch.dict(os.environ, {"TMDB_API_KEY": "key"}), patch.object(posters.httpx, "get", side_effect=fake_get):
            first = posters.movie_by_tmdb_id(9)
            second = posters.movie_by_tmdb_id(9)
        self.assertEqual(len(calls), 2)
        self.assertEqual(second, first)
        self.assertEqual((first["title"], first["year"], first["poster_url"]),
                         ("Nine", 1984, f"{posters.TMDB_IMAGE_BASE}/p.jpg"))
        self.assertEqual([(service["name"], service["type"]) for service in first["where_to_watch"]],
                         [("Stan", "subscription"), ("Apple", "rent")])

    def test_franchise_matching_handles_title_and_year_differences_without_guessing_remakes(self):
        films = [
            ["The Evil Dead", "1981", "https://boxd.it/evil1"],
            ["The Texas Chainsaw Massacre 2", "1986", "https://boxd.it/texas2"],
            ["Anchor", "1990", "https://boxd.it/anchor"],
            ["Remake", "2001", "https://boxd.it/remake"],
            ["Different Film", "2000", "https://boxd.it/different"],
            ["Twins", "2000", "https://boxd.it/twins"],
            ["Collision", "2000", "https://boxd.it/collision1"],
            ["Collision", "2002", "https://boxd.it/collision2"],
        ]
        alternate = ["Alternate", "1998", "https://boxd.it/alternate"]
        canonical = ["Canonical", "1999", "https://boxd.it/canonical"]
        archive = export_zip({
            "watched.csv": csv_text(HEADER, films + [alternate]),
            "ratings.csv": csv_text(HEADER + ["Rating"], [films[0] + ["4"]]),
            "lists/physical-media-collection.csv": csv_text(HEADER, films + [canonical]),
        })
        self.client.post("/api/import", files={"file": ("export.zip", archive, "application/zip")})
        stamp = tmdb_sync._iso(tmdb_sync._now())
        def part(id, title, year):
            return {"tmdb_id": id, "title": title, "year": year,
                    "release_date": f"{year}-01-01", "poster_path": None}
        db.save_tmdb_collection({"collection_id": 1, "name": "Examples", "updated_at": stamp, "parts": [
            part(1, "The Evil Dead", 1983), part(2, "The Texas Chainsaw Massacre Part 2", 1986),
            part(3, "Anchor", 1990), part(4, "Remake", 2000), part(5, "Remake", 2002),
            part(6, "Different Film", 2000), part(7, "Twins", 2000), part(8, "Twins", 2002),
            part(9, "External", 2001), part(10, "Canonical", 1999), part(11, "Collision", 2001),
        ]})
        db.save_tmdb_movie({"tmdb_id": 99, "cache_key": db.tmdb_cache_key("Different Film", 2000),
                            "title": "Different Film", "year": 2000, "collection_id": None,
                            "updated_at": stamp, "director_ids": []})
        db.save_tmdb_movie({"tmdb_id": 10, "cache_key": db.tmdb_cache_key("Alternate", 1998),
                            "title": "Canonical", "year": 1998, "collection_id": 1,
                            "updated_at": stamp, "director_ids": []})
        feed = b"""<rss xmlns:letterboxd="https://letterboxd.com"><channel><item>
          <letterboxd:filmTitle>External</letterboxd:filmTitle><letterboxd:filmYear>1999</letterboxd:filmYear>
          <letterboxd:memberRating>3.5</letterboxd:memberRating></item></channel></rss>"""
        response = httpx.Response(200, content=feed, request=httpx.Request("GET", "https://letterboxd.com/test/rss/"))
        with patch.dict(os.environ, {"LETTERBOXD_USERNAME": "test"}), patch.object(rss.httpx, "get", return_value=response):
            self.client.post("/api/sync-rss")
        data = self.client.get("/api/franchises").json()["franchises"][0]
        parts = {film["tmdb_id"]: film for film in data["parts"]}
        for id in (1, 2):
            self.assertTrue(parts[id]["watched"])
            self.assertTrue(parts[id]["owned"])
        self.assertEqual(parts[1]["rating"], 4)
        self.assertTrue(parts[7]["watched"])
        self.assertTrue(parts[7]["owned"])
        self.assertTrue(parts[9]["watched"])
        self.assertTrue(parts[9]["rss_watched"])
        self.assertEqual(parts[9]["rating"], 3.5)
        self.assertTrue(parts[10]["watched"])
        self.assertTrue(parts[10]["owned"])
        for id in (4, 5, 6, 8, 11):
            self.assertFalse(parts[id]["watched"])
            self.assertFalse(parts[id]["owned"])

    def test_franchise_cache_expires_and_invalidates_on_import_rss_and_tmdb_completion(self):
        self.seed_franchise_gaps()
        with patch.object(db, "load_franchise_inputs", wraps=db.load_franchise_inputs) as load:
            self.client.get("/api/franchises")
            self.client.get("/api/franchises?status=in_progress")
            self.assertEqual(load.call_count, 1)
            with patch("app.main.time.monotonic", return_value=time.monotonic() + 301):
                self.client.get("/api/franchises")
            self.assertEqual(load.call_count, 2)
            self.client.post("/api/sync-rss")
            self.client.get("/api/franchises")
            self.assertEqual(load.call_count, 3)
            async def sync_batch(movies):
                db.save_tmdb_collection({"collection_id": 20, "name": "Updated Collection",
                                         "parts": db.get_tmdb_collection(20)["parts"],
                                         "updated_at": tmdb_sync._iso(tmdb_sync._now())})
                return {"checked": 0, "resolved": 0, "unmatched": 0, "failed": 0,
                        "collections_synced": 1, "directors_synced": 0, "skipped": None}
            with patch.object(tmdb_sync, "enrich_movies_batch", side_effect=sync_batch):
                tmdb_sync._run_sync()
            self.assertIn("Updated Collection", [item["name"] for item in self.client.get("/api/franchises").json()["franchises"]])
            self.assertEqual(load.call_count, 4)
            self.import_sample()
            self.client.get("/api/franchises")
            self.assertEqual(load.call_count, 5)

    def test_franchise_mode_passes_all_gaps_and_returns_vibe_movies(self):
        self.seed_franchise_gaps()

        def generate(key, request, schema):
            data = json.loads(request[request.index('{"mode"'):])
            self.assertEqual(data["user_request"], "friday the 13th collection, spooky vibes")
            self.assertEqual({group["name"] for group in data["franchises"]},
                             {"Friday the 13th Collection", "Another Franchise Collection"})
            friday = next(group for group in data["franchises"] if group["name"] == "Friday the 13th Collection")
            other = next(group for group in data["franchises"] if group["name"] == "Another Franchise Collection")
            self.assertEqual(friday["next_movie"]["title"], "Friday the 13th: The Final Chapter")
            movie_id = next(item[0] for item in data["candidates"] if item[1] == "Spooky Standalone")
            return SimpleNamespace(text=json.dumps({
                "franchise_picks": [
                    {"candidate_id": friday["candidate_id"], "why_it_fits": "Named franchise"},
                    {"candidate_id": other["candidate_id"], "why_it_fits": "Matches the vibe"},
                ],
                "movie_picks": [{"candidate_id": movie_id, "why_it_fits": "Matches the vibe"}],
            }))

        with patch.dict(os.environ, {"GEMINI_API_KEY_FREE": "free-key"}), \
             patch.object(recommender, "_generate", side_effect=generate):
            response = self.client.post("/api/recommend", json={
                "mode": "Franchise Gap", "physical_only": True, "defer_details": True,
                "prompt": "friday the 13th collection, spooky vibes",
            })
        self.assertEqual(response.status_code, 200, response.text)
        picks = response.json()["picks"]
        self.assertEqual([pick["title"] for pick in picks],
                         ["Friday the 13th: The Final Chapter", "Another Franchise 2", "Spooky Standalone"])
        self.assertIn("3/5 watched", picks[0]["gap_or_pairing_note"])

    def test_franchise_mode_does_not_cap_vibe_movie_picks(self):
        films = [[f"Film {i}", str(2000 + i), f"https://boxd.it/film{i}"] for i in range(12)]
        archive = export_zip({
            "watched.csv": csv_text(HEADER, []),
            "lists/physical-media-collection.csv": csv_text(HEADER, films),
        })
        self.client.post("/api/import", files={"file": ("export.zip", archive, "application/zip")})
        result = SimpleNamespace(text=json.dumps({
            "franchise_picks": [],
            "movie_picks": [{"candidate_id": i, "why_it_fits": "Matches the vibe"} for i in range(1, 13)],
        }))
        with patch.dict(os.environ, {"GEMINI_API_KEY_FREE": "free-key"}), \
             patch.object(recommender, "_generate", return_value=result):
            response = self.client.post("/api/recommend", json={
                "mode": "Franchise Gap", "physical_only": True, "prompt": "all movies", "defer_details": True,
            })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(response.json()["picks"]), 12)

    def test_worldwide_franchise_and_vibe_picks_are_combined_and_deduplicated(self):
        self.seed_franchise_gaps()
        result = SimpleNamespace(text=json.dumps({
            "franchise_picks": [{"candidate_id": 1, "why_it_fits": "Named franchise"}],
            "movie_picks": [
                {"title": "Friday the 13th: The Final Chapter", "year": 1984, "why_it_fits": "Same film"},
                {"title": "Outside Movie", "year": 2000, "why_it_fits": "Matches the vibe"},
            ],
        }))
        with patch.dict(os.environ, {"GEMINI_API_KEY_FREE": "free-key"}), \
             patch.object(recommender, "_generate", return_value=result) as generate:
            response = self.client.post("/api/recommend", json={
                "mode": "Franchise Gap", "prompt": "Friday the 13th and spooky movies", "defer_details": True,
            })
        self.assertEqual(response.status_code, 200, response.text)
        picks = response.json()["picks"]
        self.assertEqual([pick["title"] for pick in picks], ["Friday the 13th: The Final Chapter", "Outside Movie"])
        self.assertEqual([pick["source"] for pick in picks], ["Physical Collection", "External Suggestion"])
        request = generate.call_args.args[1]
        data = json.loads(request[request.index('{"mode"'):])
        self.assertEqual(len(data["franchises"]), 2)

    def test_worldwide_vibe_picks_reject_watched_films(self):
        self.seed_franchise_gaps()
        result = SimpleNamespace(text=json.dumps({
            "franchise_picks": [],
            "movie_picks": [{"title": "Friday the 13th", "year": 1980, "why_it_fits": "Matches"}],
        }))
        with patch.dict(os.environ, {"GEMINI_API_KEY_FREE": "free-key"}), \
             patch.object(recommender, "_generate", return_value=result) as generate:
            response = self.client.post("/api/recommend", json={
                "mode": "Franchise Gap", "unwatched_only": False, "defer_details": True,
            })
        self.assertEqual(response.status_code, 502)
        self.assertIn("outside the selected filters", response.json()["detail"])
        self.assertEqual(generate.call_count, 2)

    def test_franchise_prompt_selects_verified_next_film_and_progress(self):
        self.seed_franchise_gaps()
        with patch.dict(os.environ, {"GEMINI_API_KEY_FREE": "free-key"}), patch.object(
            recommender, "_generate", return_value=franchise_response(franchise_ids=(1,))
        ) as generate:
            response = self.client.post("/api/recommend", json={
                "mode": "Franchise Gap", "physical_only": True, "prompt": "friday the 13th collection",
                "defer_details": True,
            })
        self.assertEqual(response.status_code, 200, response.text)
        picks = response.json()["picks"]
        self.assertEqual([pick["title"] for pick in picks], ["Friday the 13th: The Final Chapter"])
        self.assertEqual(picks[0]["gap_or_pairing_note"], "Friday the 13th Collection — 3/5 watched · 2 remaining")
        request = generate.call_args.args[1]
        data = json.loads(request[request.index('{"mode"'):])
        self.assertEqual(len(data["franchises"]), 2)
        self.assertIn("Another Franchise 2", request)

    def test_franchise_next_film_outside_scope_is_not_skipped(self):
        self.seed_franchise_gaps(include_next_on_shelf=False)

        def generate(key, request, schema):
            data = json.loads(request[request.index('{"mode"'):])
            self.assertNotIn("Friday the 13th Collection", [group["name"] for group in data["franchises"]])
            movie_id = next(item[0] for item in data["candidates"] if item[1] == "Spooky Standalone")
            return franchise_response(movie_ids=(movie_id,))

        with patch.dict(os.environ, {"GEMINI_API_KEY_FREE": "free-key"}), patch.object(
            recommender, "_generate", side_effect=generate
        ):
            response = self.client.post("/api/recommend", json={
                "mode": "Franchise Gap", "physical_only": True, "prompt": "Friday the 13th",
                "defer_details": True,
            })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["picks"][0]["title"], "Spooky Standalone")

    def test_franchise_earliest_unwatched_outside_year_range_is_not_skipped(self):
        self.seed_franchise_gaps()

        def generate(key, request, schema):
            data = json.loads(request[request.index('{"mode"'):])
            self.assertNotIn("Friday the 13th Collection", [group["name"] for group in data["franchises"]])
            return SimpleNamespace(text=json.dumps({"franchise_picks": [], "movie_picks": [
                {"title": "New Film", "year": 1990, "why_it_fits": "A good fit."},
            ]}))

        with patch.dict(os.environ, {"GEMINI_API_KEY_FREE": "free-key"}), patch.object(
            recommender, "_generate", side_effect=generate
        ):
            response = self.client.post("/api/recommend", json={
                "mode": "Franchise Gap", "prompt": "Friday the 13th", "min_year": 1986,
                "defer_details": True,
            })
        self.assertEqual(response.status_code, 200, response.text)

    def test_franchise_gap_accounts_for_rss_watches(self):
        self.seed_franchise_gaps()
        feed = b"""<rss xmlns:letterboxd="https://letterboxd.com"><channel><item>
          <letterboxd:filmTitle>Friday the 13th: The Final Chapter</letterboxd:filmTitle>
          <letterboxd:filmYear>1984</letterboxd:filmYear></item></channel></rss>"""
        rss_response = httpx.Response(200, content=feed, request=httpx.Request("GET", "https://letterboxd.com/test/rss/"))
        with patch.dict(os.environ, {"GEMINI_API_KEY_FREE": "free-key", "LETTERBOXD_USERNAME": "test"}), \
             patch.object(rss.httpx, "get", return_value=rss_response), \
             patch.object(recommender, "_generate", return_value=franchise_response(franchise_ids=(1,))):
            self.assertEqual(self.client.post("/api/sync-rss").json()["synced_count"], 1)
            response = self.client.post("/api/recommend", json={
                "mode": "Franchise Gap", "prompt": "Friday the 13th", "physical_only": True,
                "defer_details": True,
            })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["picks"][0]["title"], "Friday the 13th Part VI")
        self.assertIn("4/5 watched", response.json()["picks"][0]["gap_or_pairing_note"])

    def test_empty_franchise_model_response_is_retried_and_reported(self):
        self.seed_franchise_gaps()
        with patch.dict(os.environ, {"GEMINI_API_KEY_FREE": "free-key"}), patch.object(
            recommender, "_generate", return_value=franchise_response()
        ) as generate:
            response = self.client.post("/api/recommend", json={
                "mode": "Franchise Gap", "prompt": "Friday the 13th", "defer_details": True,
            })
        self.assertEqual(response.status_code, 502)
        self.assertIn("did not select", response.json()["detail"])
        self.assertEqual(generate.call_count, 2)

    def test_import_stats_matching_and_filters(self):
        result = self.import_sample()
        self.assertEqual(
            {key: result["stats"][key] for key in ("total_watched", "total_rated", "watchlist_count", "physical_count", "unwatched_physical_count")},
            {"total_watched": 1, "total_rated": 1, "watchlist_count": 2, "physical_count": 3, "unwatched_physical_count": 2},
        )
        self.assertIsNotNone(result["stats"]["last_imported"])
        self.assertEqual(result["summary"]["rows"]["physical"], 3)
        both = db.get_candidates(True, True, True, 1985, 1990)
        self.assertEqual([film["title"] for film in both], ["Beta", "Gamma"])
        self.assertEqual((both[0]["physical"], both[0]["watchlist"]), (1, 1))
        self.assertEqual([film["title"] for film in db.get_candidates(True, False, False, None, None)], ["Alpha", "Beta", "Delta"])
        self.assertEqual([film["title"] for film in db.get_candidates(False, True, True, None, None)], ["Beta", "Gamma"])
        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})
        self.assertEqual(self.client.get("/api/stats").json(), result["stats"])

    def test_rss_sync_stats_recommendations_and_reimport(self):
        self.import_sample()
        feed = b"""<rss xmlns:letterboxd="https://letterboxd.com"><channel>
          <item><letterboxd:filmTitle> BETA </letterboxd:filmTitle><letterboxd:filmYear>1985</letterboxd:filmYear>
            <letterboxd:watchedDate>2026-12-20</letterboxd:watchedDate></item>
          <item><letterboxd:filmTitle>Beta</letterboxd:filmTitle><letterboxd:filmYear>1985</letterboxd:filmYear>
            <letterboxd:memberRating>4.5</letterboxd:memberRating></item>
          <item><letterboxd:filmTitle>Different title</letterboxd:filmTitle><letterboxd:filmYear>2000</letterboxd:filmYear>
            <link>https://letterboxd.com/user/film/delta/</link><guid>https://boxd.it/d/</guid></item>
          <item><letterboxd:filmTitle>Outside</letterboxd:filmTitle><letterboxd:filmYear>2025</letterboxd:filmYear>
            <letterboxd:memberRating>3</letterboxd:memberRating></item>
          <item><letterboxd:filmTitle>Alpha</letterboxd:filmTitle><letterboxd:filmYear>1980</letterboxd:filmYear></item>
          <item><title>A list, not a film</title></item>
        </channel></rss>"""
        response = httpx.Response(200, content=feed, request=httpx.Request("GET", "https://letterboxd.com/test/rss/"))
        with patch.dict(os.environ, {"LETTERBOXD_USERNAME": "test"}), patch.object(rss.httpx, "get", return_value=response) as get:
            result = self.client.post("/api/sync-rss").json()
            self.assertEqual((result["status"], result["synced_count"], result["session_count"]), ("ok", 3, 3))
            self.assertEqual(result["rss_films"][0], {
                "title": "BETA", "year": 1985, "rating": 4.5,
                "watched_date": "2026-12-20", "in_physical_collection": True,
            })
            self.assertTrue(result["rss_films"][1]["in_physical_collection"])
            self.assertFalse(result["rss_films"][2]["in_physical_collection"])
            self.assertEqual(get.call_args.kwargs["timeout"], 8)
            self.assertEqual(self.client.post("/api/sync-rss").json()["synced_count"], 0)
            stats = self.client.get("/api/stats").json()
            self.assertEqual((stats["total_watched"], stats["total_rated"], stats["unwatched_physical_count"]), (4, 3, 0))
            self.assertEqual((stats["watchlist_count"], stats["physical_count"]), (2, 3))
            with patch.object(recommender, "recommend", return_value={"picks": []}) as recommend, \
                 patch.object(recommender, "build_franchise_candidates",
                              wraps=recommender.build_franchise_candidates) as build_franchises:
                self.client.post("/api/recommend", json={"physical_only": True, "defer_details": True})
                self.assertEqual(recommend.call_args.args[0], [])
                self.client.post("/api/recommend", json={
                    "mode": "Franchise Gap", "unwatched_only": False, "defer_details": True,
                })
                franchise_movies = build_franchises.call_args.args[0]
                self.assertEqual({film["title"] for film in franchise_movies if film["watched"]},
                                 {"Alpha", "Beta", "Delta", "Outside"})
                self.client.post("/api/recommend", json={"physical_only": True, "unwatched_only": False, "defer_details": True})
                self.assertEqual([film["title"] for film in recommend.call_args.args[0]], ["Alpha", "Beta", "Delta"])
            bad = self.client.post("/api/import", files={"file": ("bad.zip", b"bad", "application/zip")})
            self.assertEqual(bad.status_code, 400)
            self.assertEqual(self.client.get("/api/stats").json()["total_watched"], 4)
            self.import_sample()
            self.assertEqual(self.client.get("/api/stats").json()["total_watched"], 1)
            self.assertEqual(self.client.post("/api/sync-rss").json()["synced_count"], 3)

    def test_rss_disabled_and_failures_preserve_session(self):
        self.import_sample()
        with patch.dict(os.environ, {"LETTERBOXD_USERNAME": ""}), patch.object(rss.httpx, "get") as get:
            self.assertEqual(self.client.post("/api/sync-rss").json()["status"], "disabled")
            get.assert_not_called()
        feed = b'<rss xmlns:letterboxd="https://letterboxd.com"><channel><item><letterboxd:filmTitle>Beta</letterboxd:filmTitle><letterboxd:filmYear>1985</letterboxd:filmYear></item></channel></rss>'
        response = httpx.Response(200, content=feed, request=httpx.Request("GET", "https://letterboxd.com/test/rss/"))
        with patch.dict(os.environ, {"LETTERBOXD_USERNAME": "test"}):
            with patch.object(rss.httpx, "get", return_value=response):
                self.assertEqual(self.client.post("/api/sync-rss").json()["synced_count"], 1)
            with patch.object(rss.httpx, "get", side_effect=httpx.ConnectError("offline")):
                self.assertEqual(self.client.post("/api/sync-rss").json()["status"], "error")
            with patch.object(rss.httpx, "get", return_value=httpx.Response(200, content=b"<rss", request=response.request)):
                self.assertEqual(self.client.post("/api/sync-rss").json()["status"], "error")
            self.assertEqual(self.client.get("/api/stats").json()["total_watched"], 2)

    def test_rss_does_not_double_count_imported_ratings_or_watches(self):
        archive = export_zip({
            "watched.csv": csv_text(HEADER, [FILMS[0]]),
            "ratings.csv": csv_text(HEADER + ["Rating"], [FILMS[1] + ["4"]]),
            "watchlist.csv": csv_text(HEADER, [FILMS[1]]),
        })
        self.client.post("/api/import", files={"file": ("export.zip", archive, "application/zip")})
        feed = b'<rss xmlns:letterboxd="https://letterboxd.com"><channel><item><letterboxd:filmTitle>Beta</letterboxd:filmTitle><letterboxd:filmYear>1985</letterboxd:filmYear><letterboxd:memberRating>4</letterboxd:memberRating></item></channel></rss>'
        response = httpx.Response(200, content=feed, request=httpx.Request("GET", "https://letterboxd.com/test/rss/"))
        with patch.dict(os.environ, {"LETTERBOXD_USERNAME": "test"}), patch.object(rss.httpx, "get", return_value=response):
            self.assertEqual(self.client.post("/api/sync-rss").json()["synced_count"], 1)
            stats = self.client.get("/api/stats").json()
            self.assertEqual((stats["total_watched"], stats["total_rated"]), (2, 1))
            refreshed = export_zip({
                "watched.csv": csv_text(HEADER, [FILMS[0], FILMS[1]]),
                "ratings.csv": csv_text(HEADER + ["Rating"], [FILMS[1] + ["4"]]),
            })
            self.client.post("/api/import", files={"file": ("export.zip", refreshed, "application/zip")})
            self.assertEqual(self.client.post("/api/sync-rss").json()["synced_count"], 0)
            stats = self.client.get("/api/stats").json()
            self.assertEqual((stats["total_watched"], stats["total_rated"]), (2, 1))

    def test_favicon_served_and_linked(self):
        response = self.client.get("/favicon.svg")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "image/svg+xml")
        redirect = self.client.get("/favicon.ico", follow_redirects=False)
        self.assertEqual((redirect.status_code, redirect.headers["location"]), (301, "/favicon.svg"))
        self.assertIn('href="/favicon.svg"', self.client.get("/").text)

    def test_watch_later_survives_reimport_and_toggles(self):
        self.import_sample()
        uri = "https://boxd.it/b"
        body = {"letterboxd_uri": uri, "title": "Beta", "year": 1985, "metadata": {"why_it_fits": "Fits."}}
        self.assertEqual(self.client.post("/api/watch-later", json=body).json(), {"saved": True, "letterboxd_uri": uri})
        self.import_sample()
        items = self.client.get("/api/watch-later").json()["items"]
        self.assertEqual([(item["title"], item["why_it_fits"]) for item in items], [("Beta", "Fits.")])
        self.assertEqual(self.client.post("/api/watch-later", json=body).json()["saved"], False)
        self.assertEqual(self.client.get("/api/watch-later").json()["items"], [])
        self.client.post("/api/watch-later", json=body)
        self.assertEqual(self.client.delete("/api/watch-later/" + quote(uri, safe="")).json(), {"saved": False})
        self.assertEqual(self.client.get("/api/watch-later").json()["items"], [])
        invalid = {"letterboxd_uri": "ftp://example.com/x", "title": "X"}
        self.assertEqual(self.client.post("/api/watch-later", json=invalid).status_code, 400)

    def test_failed_import_preserves_previous_data_and_optional_files_clear(self):
        before = self.import_sample()["stats"]
        bad = export_zip({"watched.csv": "wrong,header\nx,y\n"})
        response = self.client.post("/api/import", files={"file": ("bad.zip", bad, "application/zip")})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.client.get("/api/stats").json(), before)
        missing = export_zip({"watched.csv": csv_text(HEADER, [FILMS[1]])})
        response = self.client.post("/api/import", files={"file": ("export.zip", missing, "application/zip")})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["stats"]["total_watched"], 1)
        self.assertEqual(response.json()["stats"]["physical_count"], 0)
        self.assertEqual(len(response.json()["summary"]["missing_optional_files"]), 3)

    def test_physical_list_export_v7_url_header_joins_watched(self):
        physical = (
            "Letterboxd list export v7\nDate,Name,Tags,URL,Description\n"
            "2026-01-01,Collection,,https://example.com,\n\n"
            + csv_text(
                ["Position", "Name", "Year", "URL", "Description"],
                [["1", *FILMS[0], ""], ["2", *FILMS[1], ""]],
            )
        )
        archive = export_zip({
            "watched.csv": csv_text(HEADER, [FILMS[0]]),
            "watchlist.csv": csv_text(HEADER, [FILMS[1]]),
            "lists/physical-media-collection.csv": physical,
        })
        response = self.client.post("/api/import", files={"file": ("export.zip", archive, "application/zip")})
        self.assertEqual(response.status_code, 200, response.text)
        stats = response.json()["stats"]
        self.assertEqual(stats["physical_count"], 2)
        self.assertEqual(stats["unwatched_physical_count"], 1)
        candidate = db.get_candidates(True, False, True, None, None)[0]
        self.assertEqual((candidate["title"], candidate["watchlist"]), ("Beta", 1))

    def test_database_failure_rolls_back_replacement(self):
        before = self.import_sample()["stats"]
        with db.connect() as connection:
            connection.execute("CREATE TRIGGER reject_insert BEFORE INSERT ON movies BEGIN SELECT RAISE(ABORT, 'test'); END")
        with self.assertRaises(Exception):
            db.import_zip(export_zip({"watched.csv": csv_text(HEADER, [FILMS[1]])}))
        self.assertEqual(db.get_stats(), before)

    def test_fallback_and_grounded_response(self):
        self.import_sample()
        candidates = db.get_candidates(False, False, False, None, None)
        quota = errors.ClientError(429, {"error": {"message": "quota exceeded"}})
        with patch.dict(os.environ, {"GEMINI_API_KEY_FREE": "free-key", "GEMINI_API_KEY_PAID": "paid-key"}):
            with patch.object(recommender, "_generate", side_effect=[quota, model_response(candidates)]) as generate:
                response = self.client.post("/api/recommend", json={"unwatched_only": False})
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["tier"], "paid")
        self.assertEqual([call.args[0] for call in generate.call_args_list], ["free-key", "paid-key"])
        self.assertEqual([pick["source"] for pick in result["picks"]], ["Physical Collection", "Both", "Physical Collection"])

    def test_non_quota_error_does_not_fallback_and_unknown_pick_rejected(self):
        self.import_sample()
        candidates = db.get_candidates(False, False, True, None, None)
        invalid = model_response(candidates)
        invalid.text = invalid.text.replace('"title": "Beta"', '"title": "Imaginary"')
        with patch.dict(os.environ, {"GEMINI_API_KEY_FREE": "free-key", "GEMINI_API_KEY_PAID": "paid-key"}):
            with patch.object(recommender, "_generate", return_value=invalid):
                self.assertEqual(self.client.post("/api/recommend", json={}).status_code, 502)
            failure = errors.ClientError(403, {"error": {"message": "permission denied"}})
            with patch.object(recommender, "_generate", side_effect=failure) as generate:
                self.assertEqual(self.client.post("/api/recommend", json={}).status_code, 502)
                self.assertEqual(generate.call_count, 1)

    def test_transient_gemini_errors_are_retried(self):
        self.import_sample()
        candidates = db.get_candidates(False, False, True, None, None)
        busy = errors.ServerError(503, {"error": {"message": "model overloaded"}})
        with patch.dict(os.environ, {"GEMINI_API_KEY_FREE": "free-key"}):
            with patch.object(recommender.time, "sleep"), patch.object(
                recommender, "_generate", side_effect=[busy, model_response(candidates)]
            ) as generate:
                self.assertEqual(self.client.post("/api/recommend", json={}).status_code, 200)
            self.assertEqual(generate.call_count, 2)
            with patch.object(recommender.time, "sleep"), patch.object(
                recommender, "_generate", side_effect=busy
            ) as generate:
                response = self.client.post("/api/recommend", json={})
        self.assertEqual(response.status_code, 502)
        self.assertIn("busy", response.json()["detail"])
        self.assertEqual(generate.call_count, recommender.GENERATE_ATTEMPTS)

    def test_year_validation_and_insufficient_candidates(self):
        self.import_sample()
        self.assertEqual(self.client.post("/api/recommend", json={"min_year": 2000, "max_year": 1980}).status_code, 422)
        with patch.dict(os.environ, {"GEMINI_API_KEY_FREE": "free-key"}):
            response = self.client.post("/api/recommend", json={"physical_only": True, "min_year": 1995})
        self.assertEqual(response.status_code, 502)
        self.assertIn("three matching", response.json()["detail"])

    def test_franchise_gap_includes_full_watched_history_outside_filters(self):
        self.seed_franchise_gaps()
        with patch.dict(os.environ, {"GEMINI_API_KEY_FREE": "free-key"}), patch.object(
            recommender, "_generate", return_value=franchise_response(franchise_ids=(1,))
        ) as generate:
            response = self.client.post("/api/recommend", json={
                "mode": "Franchise Gap", "physical_only": True, "min_year": 1984,
                "prompt": "Friday the 13th", "defer_details": True,
            })
        self.assertEqual(response.status_code, 200, response.text)
        request = generate.call_args.args[1]
        data = json.loads(request[request.index('{"mode"'):])
        self.assertNotIn("watched_history", data)
        self.assertEqual(data["franchises"][0]["note"], "Friday the 13th Collection — 3/5 watched · 2 remaining")
        self.assertEqual(response.json()["picks"][0]["title"], "Friday the 13th: The Final Chapter")

    def test_franchise_gap_accepts_fewer_than_three_started_franchise_picks(self):
        self.seed_franchise_gaps(include_next_on_shelf=False)
        with patch.dict(os.environ, {"GEMINI_API_KEY_FREE": "free-key"}), patch.object(
            recommender, "_generate", return_value=franchise_response(franchise_ids=(1,))
        ):
            response = self.client.post("/api/recommend", json={
                "mode": "Franchise Gap", "prompt": "Friday the 13th", "defer_details": True,
            })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(response.json()["picks"]), 1)
        self.assertEqual(response.json()["picks"][0]["source"], "External Suggestion")

    def test_director_gap_is_distinct_and_has_watched_history(self):
        self.import_sample()
        candidates = db.get_candidates(False, False, True, None, None)
        with patch.dict(os.environ, {"GEMINI_API_KEY_FREE": "free-key"}), patch.object(
            recommender, "_generate", return_value=model_response(candidates)
        ) as generate:
            response = self.client.post("/api/recommend", json={"mode": "Director Gap"})
        self.assertEqual(response.status_code, 200, response.text)
        request = generate.call_args.args[1]
        data = json.loads(request[request.index('{"mode"'):])
        self.assertEqual(data["watched_history"], [{"title": "Alpha", "year": 1980}])
        self.assertIn("any film", request)
        self.assertNotIn("earliest unwatched", request)

    def test_franchise_gap_excludes_rewatches_even_if_unwatched_filter_is_off(self):
        self.seed_franchise_gaps()
        with patch.dict(os.environ, {"GEMINI_API_KEY_FREE": "free-key"}), patch.object(
            recommender, "_generate", return_value=franchise_response(franchise_ids=(99,))
        ) as generate:
            response = self.client.post("/api/recommend", json={
                "mode": "Franchise Gap", "unwatched_only": False, "prompt": "Friday the 13th",
                "defer_details": True,
            })
        self.assertEqual(response.status_code, 502)
        self.assertIn("outside the selected filters", response.json()["detail"])
        request = generate.call_args.args[1]
        data = json.loads(request[request.index('{"mode"'):])
        self.assertIn({"title": "Friday the 13th", "year": 1980}, data["excluded"])

    def test_sdk_serializes_pydantic_schema_without_network(self):
        response_body = json.dumps({
            "candidates": [{
                "content": {"role": "model", "parts": [{"text": '{"picks": []}'}]},
                "finishReason": "STOP",
            }]
        })
        fake_response = _api_client.SdkHttpResponse(body=response_body, headers={})
        with patch.object(_api_client.BaseApiClient, "request", return_value=fake_response) as request:
            response = recommender._generate("test-key", "test prompt")
        self.assertEqual(response.text, '{"picks": []}')
        sent = request.call_args.args[2]
        self.assertEqual(sent["generationConfig"]["responseMimeType"], "application/json")
        self.assertIn("picks", sent["generationConfig"]["responseSchema"]["properties"])
        with patch.object(_api_client.BaseApiClient, "request", return_value=fake_response) as request:
            recommender._generate("test-key", "test prompt", recommender.CandidatePicks)
        schema = request.call_args.args[2]["generationConfig"]["responseSchema"]
        pick_schema = schema["properties"]["picks"]["items"]
        self.assertIn("candidate_id", pick_schema["properties"])
        self.assertIn("candidate_id", pick_schema["required"])
        self.assertNotIn("title", pick_schema["properties"])
        for response_schema in (recommender.FranchiseScopedPicks, recommender.FranchiseWorldwidePicks):
            with self.subTest(schema=response_schema.__name__), patch.object(
                _api_client.BaseApiClient, "request", return_value=fake_response
            ) as request:
                recommender._generate("test-key", "test prompt", response_schema)
                schema = request.call_args.args[2]["generationConfig"]["responseSchema"]
                self.assertEqual(set(schema["properties"]), {"franchise_picks", "movie_picks"})
                self.assertNotIn("maxItems", schema["properties"]["franchise_picks"])
                self.assertNotIn("maxItems", schema["properties"]["movie_picks"])

    def test_connection_errors_are_reported(self):
        self.import_sample()
        with patch.dict(os.environ, {"GEMINI_API_KEY_FREE": "free-key"}):
            with patch.object(recommender, "_generate", side_effect=httpx.ReadTimeout("timeout")):
                response = self.client.post("/api/recommend", json={})
        self.assertEqual(response.status_code, 502)
        self.assertIn("Could not connect", response.json()["detail"])

    def test_collection_ids_resolve_ambiguous_titles_and_restore_exact_metadata(self):
        candidates = [
            {"title": "Same", "year": 2000, "letterboxd_uri": "https://boxd.it/a",
             "physical": 1, "watchlist": 0, "watched": 0},
            {"title": "Same", "year": 2000, "letterboxd_uri": "https://boxd.it/b",
             "physical": 0, "watchlist": 1, "watched": 0},
            {"title": "Another", "year": 2001, "letterboxd_uri": None,
             "physical": 1, "watchlist": 1, "watched": 0},
        ]
        reply = SimpleNamespace(text=json.dumps({"picks": [
            {"candidate_id": i, "why_it_fits": "Fits"} for i in [2, 1, 3]
        ]}))
        with patch.dict(os.environ, {"GEMINI_API_KEY_FREE": "free-key"}), patch.object(
            recommender, "_generate", return_value=reply
        ):
            result = recommender.recommend(candidates, [], "", "Mood / Vibe Pick")
        self.assertEqual([pick["letterboxd_uri"] for pick in result["picks"]],
                         ["https://boxd.it/b", "https://boxd.it/a", None])
        self.assertEqual([pick["source"] for pick in result["picks"]],
                         ["Watchlist", "Physical Collection", "Both"])

    def test_invalid_collection_id_is_retried_without_returning_an_outside_pick(self):
        self.import_sample()
        candidates = db.get_candidates(False, False, True, None, None)
        def reply(ids):
            return SimpleNamespace(text=json.dumps({"picks": [
                {"candidate_id": i, "why_it_fits": "Fits"} for i in ids
            ]}))
        with patch.dict(os.environ, {"GEMINI_API_KEY_FREE": "free-key"}), patch.object(
            recommender, "_generate", side_effect=[reply([1, 2, 99]), reply([1, 2, 3])]
        ) as generate:
            result = recommender.recommend(candidates, [], "", "Mood / Vibe Pick")
        self.assertEqual(generate.call_count, 2)
        self.assertEqual([pick["title"] for pick in result["picks"]], [m["title"] for m in candidates])

    def test_invalid_or_duplicate_collection_ids_fail_after_retry(self):
        self.import_sample()
        candidates = db.get_candidates(False, False, True, None, None)
        with patch.dict(os.environ, {"GEMINI_API_KEY_FREE": "free-key"}):
            for ids in ([1, 2, 99], [1, 1, 2], [0, 1, 2], [True, 1, 2]):
                with self.subTest(ids=ids), patch.object(
                    recommender, "_generate", return_value=collection_response(ids)
                ) as generate:
                    with self.assertRaises(recommender.RecommendationError):
                        recommender.recommend(candidates, [], "", "Mood / Vibe Pick")
                    self.assertEqual(generate.call_count, 2)

    def test_collection_validation_retry_preserves_paid_quota_fallback(self):
        self.import_sample()
        candidates = db.get_candidates(False, False, True, None, None)
        quota = errors.ClientError(429, {"error": {"message": "quota exceeded"}})
        with patch.dict(os.environ, {"GEMINI_API_KEY_FREE": "free-key", "GEMINI_API_KEY_PAID": "paid-key"}), patch.object(
            recommender, "_generate", side_effect=[collection_response([1, 2, 99]), quota, collection_response()]
        ) as generate:
            result = recommender.recommend(candidates, [], "", "Mood / Vibe Pick")
        self.assertEqual(result["tier"], "paid")
        self.assertEqual([call.args[0] for call in generate.call_args_list], ["free-key", "free-key", "paid-key"])

    def test_collection_prompt_is_compact_and_uses_distinct_ids(self):
        candidates = [
            {"title": f"Film {i}", "year": 2000, "letterboxd_uri": f"https://boxd.it/{i}",
             "physical": 1, "watchlist": i % 2, "watched": 0}
            for i in range(600)
        ]
        candidates.extend([
            {"title": "Same", "year": 2001, "letterboxd_uri": "https://boxd.it/a",
             "physical": 1, "watchlist": 0, "watched": 1},
            {"title": "Same", "year": 2001, "letterboxd_uri": "https://boxd.it/b",
             "physical": 0, "watchlist": 1, "watched": 0},
        ])
        request = recommender._build_request(candidates, [], "", "Mood / Vibe Pick", None)
        data = json.loads(request[request.index('{"mode"'):])
        self.assertEqual(len(data["candidates"]), len(candidates))
        self.assertEqual(data["candidates"][1], [2, "Film 1", 2000, "PL"])
        self.assertEqual(data["candidates"][-2:], [
            [601, "Same", 2001, "PW"],
            [602, "Same", 2001, "L"],
        ])
        self.assertLess(len(request.encode("utf-8")), len(json.dumps(candidates).encode("utf-8")) / 2)
        picks = recommender._resolve_candidate_picks(collection_response([602, 1, 601]), candidates)
        self.assertEqual([pick.letterboxd_uri for pick in picks],
                         ["https://boxd.it/b", "https://boxd.it/0", "https://boxd.it/a"])

    def test_deferred_details_keep_recommendations_separate_and_enforce_runtime(self):
        self.import_sample()
        candidates = db.get_candidates(False, False, True, None, None)
        env = {"GEMINI_API_KEY_FREE": "free-key"}
        with patch.dict(os.environ, env), patch.object(
            recommender, "_generate", return_value=collection_response()
        ), patch.object(posters, "movie_info", return_value={"runtime": 130}) as lookup:
            response = self.client.post("/api/recommend", json={
                "physical_only": True, "watchlist_only": True, "defer_details": True, "max_runtime": 90,
            })
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(len(response.json()["picks"]), 3)
            lookup.assert_not_called()
            pick = response.json()["picks"][0]
            details = self.client.post("/api/movie-details", json={
                "title": pick["title"], "year": pick["year"], "source": pick["source"], "max_runtime": 90,
            })
        self.assertEqual(details.status_code, 200)
        self.assertFalse(details.json()["within_runtime"])
        self.assertEqual(details.json()["metadata"]["runtime"], 130)

    def test_collection_response_restores_uris_not_sent_in_compact_prompt(self):
        self.import_sample()
        candidates = db.get_candidates(False, False, True, None, None)
        with patch.dict(os.environ, {"GEMINI_API_KEY_FREE": "free-key"}), patch.object(
            recommender, "_generate", return_value=collection_response()
        ):
            response = self.client.post("/api/recommend", json={
                "physical_only": True, "watchlist_only": True, "defer_details": True,
            })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            [pick["letterboxd_uri"] for pick in response.json()["picks"]],
            [movie["letterboxd_uri"] for movie in candidates],
        )

    def test_details_preserve_unknown_runtime_and_skip_watchmode_for_physical(self):
        with patch.object(posters, "movie_info", return_value={"runtime": None}), patch.object(
            omdb, "ratings", return_value={}
        ), patch.object(watchmode, "availability") as lookup:
            response = self.client.post("/api/movie-details", json={
                "title": "Alpha", "year": 1980, "source": "Physical Collection", "max_runtime": 90,
            })
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["within_runtime"])
        lookup.assert_not_called()

    def test_posters_come_from_tmdb_and_are_cached(self):
        self.import_sample()
        candidates = db.get_candidates(False, False, True, None, None)
        search = [{"id": 2, "poster_path": "/beta.jpg", "release_date": "1985-06-01"}]
        details = {
            "runtime": 112, "genres": ["Drama", "Comedy"], "director": "Jane Doe",
            "tmdb_rating": 7.4, "tmdb_votes": 900, "overview": "A movie synopsis.",
        }
        env = {"GEMINI_API_KEY_FREE": "free-key", "TMDB_API_KEY": "tmdb-key"}
        with patch.dict(os.environ, env), patch.object(recommender, "_generate", return_value=model_response(candidates)):
            with patch.object(posters, "_search", return_value=search) as tmdb:
                with patch.object(posters, "_details", return_value=details) as detail_lookup:
                    first = self.client.post("/api/recommend", json={}).json()
                    second = self.client.post("/api/recommend", json={}).json()
        pick = first["picks"][0]
        self.assertEqual(pick["poster_url"], "https://image.tmdb.org/t/p/w342/beta.jpg")
        self.assertEqual((pick["runtime"], pick["genres"], pick["director"]), (112, ["Drama", "Comedy"], "Jane Doe"))
        self.assertEqual(pick["overview"], "A movie synopsis.")
        self.assertEqual(second["picks"][0], pick)
        self.assertEqual(tmdb.call_count, 3)
        self.assertEqual(detail_lookup.call_count, 3)

    def test_posters_are_optional_without_tmdb_key(self):
        self.import_sample()
        candidates = db.get_candidates(False, False, True, None, None)
        with patch.dict(os.environ, {"GEMINI_API_KEY_FREE": "free-key"}, clear=False):
            os.environ.pop("TMDB_API_KEY", None)
            with patch.object(recommender, "_generate", return_value=model_response(candidates)):
                with patch.object(posters, "_search") as tmdb:
                    result = self.client.post("/api/recommend", json={}).json()
        self.assertFalse(tmdb.called)
        self.assertTrue(all(pick["poster_url"] is None for pick in result["picks"]))
        self.assertTrue(all(pick["overview"] is None for pick in result["picks"]))

    def test_tmdb_synopsis_is_read_from_details(self):
        response = httpx.Response(200, json={"overview": "A synopsis.", "credits": {}}, request=httpx.Request("GET", "https://example.com"))
        with patch.object(posters.httpx, "get", return_value=response):
            self.assertEqual(posters._details("key", 1)["overview"], "A synopsis.")

    def test_legacy_tmdb_cache_refreshes_and_preserves_metadata_on_failure(self):
        posters._store("Beta", 1985, {"poster_path": "/old.jpg", "runtime": 90})
        refreshed = {"poster_path": "/new.jpg", "runtime": 95, "overview": "New synopsis."}
        with patch.dict(os.environ, {"TMDB_API_KEY": "tmdb-key"}), patch.object(
            posters, "_lookup", side_effect=[httpx.ConnectError("offline"), refreshed]
        ) as lookup:
            first = posters.movie_info("Beta", 1985)
            self.assertEqual(first["runtime"], 90)
            self.assertIsNone(first["overview"])
            second = posters.movie_info("Beta", 1985)
            self.assertEqual(second["overview"], "New synopsis.")
            self.assertEqual(posters.movie_info("Beta", 1985), second)
        self.assertEqual(lookup.call_count, 2)

    def test_legacy_tmdb_cache_keeps_details_when_refresh_finds_no_match(self):
        posters._store("Beta", 1985, {"poster_path": "/old.jpg", "runtime": 90})
        with patch.dict(os.environ, {"TMDB_API_KEY": "tmdb-key"}), patch.object(
            posters, "_lookup", return_value={}
        ) as lookup:
            first = posters.movie_info("Beta", 1985)
            self.assertEqual(first["runtime"], 90)
            self.assertIsNone(first["overview"])
            self.assertEqual(posters.movie_info("Beta", 1985), first)
        self.assertEqual(lookup.call_count, 1)

    def test_max_runtime_drops_long_picks_and_rejects_other_values(self):
        self.import_sample()
        candidates = db.get_candidates(False, False, True, None, None)
        self.assertEqual(self.client.post("/api/recommend", json={"max_runtime": 100}).status_code, 422)
        env = {"GEMINI_API_KEY_FREE": "free-key", "TMDB_API_KEY": "tmdb-key"}
        with patch.dict(os.environ, env), patch.object(recommender, "_generate", return_value=model_response(candidates)) as generate:
            with patch.object(posters, "movie_info", return_value={"runtime": 130}):
                result = self.client.post("/api/recommend", json={"max_runtime": 90}).json()
            self.assertEqual(result["picks"], [])
            self.assertIn("105 minutes or less", generate.call_args.args[1])
            with patch.object(posters, "movie_info", return_value={"runtime": None}):
                kept = self.client.post("/api/recommend", json={"max_runtime": 90}).json()
        self.assertTrue(kept["picks"])

    def test_worldwide_picks_allow_external_films_but_not_watched_ones(self):
        self.import_sample()
        env = {"GEMINI_API_KEY_FREE": "free-key", "WATCHMODE_API_KEY": "wm-key"}

        def reply(*picks):
            films = [{"title": title, "year": year, "source": "External Suggestion", "why_it_fits": "Fits."}
                     for title, year in picks]
            return SimpleNamespace(text=json.dumps({"picks": films}))

        external = reply(("Army of Darkness", 1992), ("Evil Dead Rise", 2023), ("Delta", 2000))
        with patch.dict(os.environ, env), patch.object(recommender, "_generate", return_value=external):
            with patch.object(watchmode, "_fetch", return_value=[]) as fetch:
                result = self.client.post("/api/recommend", json={}).json()
        self.assertEqual(
            {pick["title"]: pick["source"] for pick in result["picks"]},
            {"Army of Darkness": "External Suggestion", "Evil Dead Rise": "External Suggestion", "Delta": "Physical Collection"},
        )
        # Only films outside the physical collection are checked on Watchmode.
        self.assertEqual(fetch.call_count, 2)

        watched = reply(("Alpha", 1980), ("Army of Darkness", 1992), ("Evil Dead Rise", 2023))
        with patch.dict(os.environ, env), patch.object(recommender, "_generate", return_value=watched):
            response = self.client.post("/api/recommend", json={})
        self.assertEqual(response.status_code, 502)

        self.import_sample()
        candidates = db.get_candidates(False, False, True, None, None)
        fetched = {"rotten_tomatoes": 94.0, "metascore": 80.0, "imdb_rating": 7.5}
        env = {"GEMINI_API_KEY_FREE": "free-key", "OMDB_API_KEY": "omdb-key"}
        with patch.dict(os.environ, env), patch.object(recommender, "_generate", return_value=model_response(candidates)):
            with patch.object(omdb, "_fetch", return_value=fetched) as fetch:
                first = self.client.post("/api/recommend", json={}).json()
                second = self.client.post("/api/recommend", json={}).json()
        self.assertEqual(first["picks"][0]["rotten_tomatoes"], 94.0)
        self.assertEqual(second["picks"][0]["metascore"], 80.0)
        self.assertEqual(fetch.call_count, 3)
        with patch.dict(os.environ, {"GEMINI_API_KEY_FREE": "free-key"}, clear=False):
            os.environ.pop("OMDB_API_KEY", None)
            with patch.object(recommender, "_generate", return_value=model_response(candidates)):
                with patch.object(omdb, "_fetch") as fetch:
                    result = self.client.post("/api/recommend", json={}).json()
        self.assertFalse(fetch.called)
        self.assertIsNone(result["picks"][0]["rotten_tomatoes"])

    def test_watchmode_only_checks_watchlist_only_picks(self):
        self.import_sample()
        candidates = db.get_candidates(False, False, True, None, None)
        sources = {"Beta": "Both", "Gamma": "Watchlist", "Delta": "Physical Collection"}
        services = [{"name": "Netflix", "type": "subscription", "url": "https://netflix.com"}]
        env = {"GEMINI_API_KEY_FREE": "free-key", "WATCHMODE_API_KEY": "wm-key"}
        with patch.dict(os.environ, env), patch.object(recommender, "_generate", return_value=model_response(candidates)):
            with patch.object(watchmode, "_fetch", return_value=[{**services[0], "type": "sub"}]) as fetch:
                first = self.client.post("/api/recommend", json={}).json()
                self.client.post("/api/recommend", json={})
        picks = {pick["title"]: pick for pick in first["picks"]}
        self.assertEqual(picks["Gamma"]["where_to_watch"], services)
        self.assertIsNone(picks["Beta"].get("where_to_watch"))
        self.assertIsNone(picks["Delta"].get("where_to_watch"))
        self.assertEqual(fetch.call_count, 1)
        self.assertEqual(fetch.call_args.args[1:], ("Gamma", 1990))

    def test_watchmode_refetches_entries_older_than_ttl(self):
        env = {"WATCHMODE_API_KEY": "wm-key"}
        with patch.dict(os.environ, env), patch.object(watchmode, "_fetch", return_value=[]) as fetch:
            watchmode.availability("Gamma", 1990)
            watchmode.availability("Gamma", 1990)
            self.assertEqual(fetch.call_count, 1)
            with db.connect() as connection:
                entry = json.loads(connection.execute("SELECT data FROM watchmode_cache").fetchone()["data"])
                entry["fetched_at"] = (datetime.now(timezone.utc) - watchmode.CACHE_TTL - timedelta(days=1)).isoformat()
                connection.execute("UPDATE watchmode_cache SET data = ?", (json.dumps(entry),))
            watchmode.availability("Gamma", 1990)
        self.assertEqual(fetch.call_count, 2)


class WatchProviderTypeTests(unittest.TestCase):
    def test_parse_types_accepts_aliases_normalises_and_falls_back(self):
        self.assertEqual(watch_providers.parse_types(" Flatrate, STREAM ,rent,rent"),
                         frozenset({"subscription", "rent"}))
        self.assertEqual(watch_providers.parse_types(""), frozenset({"subscription", "rent", "buy"}))
        self.assertEqual(watch_providers.parse_types(None), frozenset({"subscription", "rent", "buy"}))
        with self.assertRaises(ValueError):
            watch_providers.parse_types("flatrate,free")

    def test_filter_providers_keeps_only_enabled_types_with_display_labels(self):
        services = [
            {"name": "Stan", "type": "flatrate", "url": None},
            {"name": "Apple", "type": "rent", "url": None},
            {"name": "Google", "type": "buy", "url": None},
            {"name": "Tubi", "type": "free", "url": None},
        ]
        with patch.object(watch_providers, "ENABLED_TYPES", frozenset({"subscription"})):
            self.assertEqual(watch_providers.filter_providers(services),
                             [{"name": "Stan", "type": "subscription", "url": None}])
            self.assertEqual(watch_providers.filter_providers([services[1], services[2]]), [])


class TmdbCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        for patcher in (
            patch.object(db, "DB_PATH", Path(self.temp.name) / "movies.db"),
            patch.object(tmdb_sync, "REQUEST_DELAY", 0),
            patch.dict(os.environ, {"TMDB_API_KEY": "test", "TMDB_CACHE_TTL_DAYS": "90"}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        db.init_db()

    def test_refresh_returns_while_sync_runs_and_reports_progress(self):
        started = threading.Event()
        release = threading.Event()
        finished_request = threading.Event()
        responses = []
        batches = []

        async def slow_sync(movies):
            batches.append(movies)
            started.set()
            await asyncio.to_thread(release.wait)
            return {"checked": len(movies), "resolved": 1, "unmatched": 0, "failed": 0,
                    "collections_synced": 0, "directors_synced": 0, "skipped": None}

        with patch.object(tmdb_sync, "enrich_movies_batch", side_effect=slow_sync), \
             patch.object(db, "get_rss_movies", return_value=[{"id": 1, "title": "Alpha", "year": 1980}]), \
             TestClient(app) as client:
            def request_refresh():
                try:
                    responses.append(client.post("/api/sync-tmdb"))
                finally:
                    finished_request.set()

            request_thread = threading.Thread(target=request_refresh)
            request_thread.start()
            try:
                self.assertTrue(started.wait(2))
                self.assertTrue(finished_request.wait(2), "Refresh request waited for the sync to finish")
                self.assertEqual(responses[0].status_code, 202)
                self.assertTrue(client.get("/api/tmdb-status").json()["syncing"])
                response = client.post("/api/sync-tmdb")
                self.assertEqual(response.status_code, 202)
                self.assertFalse(response.json()["started"])
            finally:
                release.set()
                request_thread.join(5)

            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                status = client.get("/api/tmdb-status").json()
                if not status["syncing"]:
                    break
                time.sleep(0.01)
            self.assertFalse(status["syncing"])
            self.assertEqual(status["sync_result"]["failed"], 0)
            self.assertEqual(len(batches), 2)

    def test_background_sync_exception_is_visible_and_retryable(self):
        async def failing_sync(movies):
            raise RuntimeError("simulated failure")

        with patch.object(tmdb_sync, "enrich_movies_batch", side_effect=failing_sync), \
             TestClient(app) as client:
            response = client.post("/api/sync-tmdb")
            self.assertEqual(response.status_code, 202)
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                status = client.get("/api/tmdb-status").json()
                if not status["syncing"]:
                    break
                time.sleep(0.01)
            self.assertFalse(status["syncing"])
            self.assertIn("failed", status["sync_error"])

    def test_missing_director_is_reported_as_pending_related_data(self):
        db.save_tmdb_movie({"tmdb_id": 1, "cache_key": db.tmdb_cache_key("Alpha", 1980),
                            "title": "Alpha", "year": 1980, "collection_id": 10,
                            "updated_at": tmdb_sync._iso(tmdb_sync._now()), "director_ids": [7]})
        result = tmdb_sync.status([{"title": "Alpha", "year": 1980}])
        self.assertEqual(result["pending_count"], 0)
        self.assertEqual(result["missing_related_count"], 2)

    def test_fresh_cache_makes_no_request(self):
        key = db.tmdb_cache_key("Alpha", 1980)
        db.save_tmdb_movie({"tmdb_id": 1, "cache_key": key, "title": "Alpha", "year": 1980,
                            "collection_id": None, "updated_at": tmdb_sync._iso(tmdb_sync._now()),
                            "director_ids": [7]})
        calls = []
        transport = httpx.MockTransport(lambda request: calls.append(request) or httpx.Response(500))

        async def run():
            async with tmdb_sync.TmdbClient(key="test", transport=transport) as tmdb:
                return await tmdb_sync.resolve_and_cache_movie("Alpha", 1980, tmdb)

        record = asyncio.run(run())
        self.assertEqual(record["tmdb_id"], 1)
        self.assertEqual(calls, [])

    def test_429_is_retried_after_retry_after(self):
        responses = [
            httpx.Response(429, headers={"Retry-After": "0"}),
            httpx.Response(200, json={"name": "Mad Max", "parts": [
                {"id": 1, "title": "Mad Max", "release_date": "1979-04-12", "poster_path": None},
            ]}),
        ]
        calls = []
        transport = httpx.MockTransport(lambda request: calls.append(request) or responses.pop(0))

        async def run():
            async with tmdb_sync.TmdbClient(key="test", transport=transport) as tmdb:
                return await tmdb_sync.sync_collection(10, tmdb)

        record = asyncio.run(run())
        self.assertEqual(len(calls), 2)
        self.assertEqual([part["tmdb_id"] for part in record["parts"]], [1])
        self.assertEqual(db.get_tmdb_collection(10)["name"], "Mad Max")

    def test_gap_inputs_use_films_key_for_franchises(self):
        db.save_tmdb_collection({"collection_id": 10, "name": "Mad Max", "updated_at": tmdb_sync._iso(tmdb_sync._now()),
                                 "parts": [{"tmdb_id": 1, "title": "Mad Max", "release_date": "1979-04-12",
                                            "year": 1979, "poster_path": None}]})
        inputs = db.load_tmdb_gap_inputs()
        self.assertEqual(inputs["collections"][0]["films"][0]["tmdb_id"], 1)

    def test_physical_scope_limits_missing_films(self):
        movies = [
            {"title": "Mad Max", "year": 1979, "watched": True, "physical": False, "watchlist": False},
            {"title": "The Road Warrior", "year": 1981, "watched": False, "physical": False, "watchlist": False},
            {"title": "Fury Road", "year": 2015, "watched": False, "physical": True, "watchlist": False},
        ]
        films = [
            {"tmdb_id": 1, "title": "Mad Max", "release_date": "1979-04-12", "year": 1979, "poster_path": None},
            {"tmdb_id": 2, "title": "The Road Warrior", "release_date": "1981-12-11", "year": 1981, "poster_path": None},
            {"tmdb_id": 3, "title": "Fury Road", "release_date": "2015-05-15", "year": 2015, "poster_path": None},
        ]
        tmdb_inputs = {
            "movie_ids": {db.tmdb_cache_key(m["title"], m["year"]): i for i, m in enumerate(movies, start=1)},
            "collections": [{"name": "Mad Max", "films": films}],
            "directors": [],
        }
        scope = [m for m in movies if m["physical"]]
        report = recommender.build_gap_report(movies, tmdb_inputs, scope_movies=scope, today="2030-01-01")
        self.assertEqual(len(report["franchise_gaps"]), 1)
        gap = report["franchise_gaps"][0]
        self.assertEqual(gap["missing"], [{"title": "Fury Road", "year": 2015}])
        self.assertEqual(gap["note"], "Mad Max — 1/3 watched · 2 remaining")

        unscoped = recommender.build_gap_report(movies, tmdb_inputs, scope_movies=None, today="2030-01-01")
        self.assertEqual(unscoped["franchise_gaps"][0]["missing_count"], 2)

    def test_tmdb_cache_survives_zip_reimport(self):
        key = db.tmdb_cache_key("Alpha", 1980)
        db.save_tmdb_movie({"tmdb_id": 1, "cache_key": key, "title": "Alpha", "year": 1980,
                            "collection_id": None, "updated_at": tmdb_sync._iso(tmdb_sync._now()),
                            "director_ids": []})
        db.import_zip(sample_export())
        self.assertIsNotNone(db.get_tmdb_movie(key))

    def test_status_counts_expired_and_pending(self):
        fresh = tmdb_sync._iso(tmdb_sync._now())
        old = tmdb_sync._iso(tmdb_sync._now() - timedelta(days=200))
        db.save_tmdb_movie({"tmdb_id": 1, "cache_key": db.tmdb_cache_key("Alpha", 1980), "title": "Alpha",
                            "year": 1980, "collection_id": 10, "updated_at": fresh, "director_ids": []})
        db.save_tmdb_collection({"collection_id": 10, "name": "Mad Max", "parts": [], "updated_at": old})
        movies = [{"title": "Alpha", "year": 1980}, {"title": "Beta", "year": 1985}]
        result = tmdb_sync.status(movies)
        self.assertEqual(
            {key: result[key] for key in ("enabled", "movies_cached", "collections_cached", "expired_count", "pending_count")},
            {"enabled": True, "movies_cached": 1, "collections_cached": 1, "expired_count": 1, "pending_count": 1},
        )


if __name__ == "__main__":
    unittest.main()
