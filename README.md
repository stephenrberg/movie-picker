# Movie Picker

A self-hosted dashboard that imports a Letterboxd export and asks Gemini to recommend movies from your physical collection and watchlist.

## Setup

1. Copy the configuration and add your Gemini API key(s):

   ```sh
   cp .env.example .env
   ```

   On Windows PowerShell, use `Copy-Item .env.example .env`. Set `GEMINI_API_KEY_FREE` and optionally `GEMINI_API_KEY_PAID`. The paid key is used if the free key hits a quota or rate limit; if only a paid key is configured, it is used directly. The default model is `gemini-3.5-flash-lite`; set `GEMINI_MODEL` to a model available to your keys if needed. Optionally set `LETTERBOXD_USERNAME` to sync recent logged watches from your public Letterboxd RSS feed. Optionally set `TMDB_API_KEY` (a free TMDB API key) to show movie posters, runtime, genres, director and TMDB rating on the picks; without it, the cards show a placeholder and no extra details. TMDB also feeds the persistent cache of movies, franchises and directors used by Director / Franchise Gap; `TMDB_CACHE_TTL_DAYS` (default `90`) sets how long those entries stay fresh before they are refreshed. Optionally set `OMDB_API_KEY` (a free key from omdbapi.com) to also show Rotten Tomatoes and Metascore scores. Optionally set `WATCHMODE_API_KEY` (a free key from api.watchmode.com) to show where a pick can be watched in Australia. Watchmode's free plan has a monthly credit limit, so it is only queried for picks that aren't in your physical collection; those films are never looked up.

2. Start the app:

   ```sh
   docker compose up -d --build
   ```

3. Open `http://localhost:8080`, or point Nginx Proxy Manager at the server's port 8080. Export your data from Letterboxd, then upload the ZIP on the dashboard.

The SQLite database persists in `./data/movies.db`. Back up this directory to preserve your import. The upload button shows the date of the last successful import and, after one day, how many full days old it is; this is not the date the ZIP was exported. Each successful import **replaces** the previous one; missing optional files are treated as empty and shown in the import summary. `watched.csv` is required. The physical collection must be exported as `lists/physical-media-collection.csv`. ZIP uploads are limited to 20 MB, and the relevant uncompressed CSVs to 50 MB total.

When configured, RSS sync runs on page load and after an import. Recent feed entries not already watched in the export count as watched and are excluded by Unwatched only; they do not change the database or watchlist. The RSS feed covers only recent logged activity, so it does not replace a full export. Synced watches are kept in memory per application process until restart or the next successful import; the page syncs again after importing. Failed syncs leave the existing session cache intact.

## Using the picker

- With neither scope selected, picks can be any film in the world, and films you've watched are excluded while Unwatched only is on. Selecting the physical collection and/or watchlist limits candidates to those films.
- Unwatched only is on by default. Clearing it also includes watched films as candidates (rewatches). Year filters are inclusive. Films without a year remain in your statistics but are not candidates.
- Director Gap suggests films by directors you've watched, without requiring release order. Franchise Gap sends Gemini your request and the eligible TMDB franchises, each with its earliest unwatched released film and progress. Gemini considers franchises named in your request, other franchises matching its vibe, and individual movies matching it. Franchise picks always use the supplied next film; if that film is outside the selected scope or year range, the franchise is ineligible. Individual movie picks still respect those filters, and rewatches are excluded even when Unwatched only is off. There is no app-imposed limit on the number of picks in this mode.
- Director / Franchise Gap uses complete TMDB filmographies rather than only your watched history. It stores each franchise (collection) and director's released films in SQLite, and those tables survive a new Letterboxd ZIP import. An entry is active when you have watched at least one released film from it and at least one released film is still missing. Only those active gap lists are sent to Gemini, which picks the next watches. With Physical collection or Watchlist selected, missing films are limited to those scopes; otherwise unowned films can be suggested. The note shows progress, for example `Mad Max — 3/5 watched · 2 remaining`.
- TMDB cache: after an import and after RSS sync, the app looks up only new or expired movies in the background. The status line under the upload controls shows cached movies, franchises and directors. **Refresh stale** (or `POST /api/sync-tmdb`) starts a background refresh; the status line updates until it finishes. Large libraries can take minutes. Cached results persist if the app restarts, and a subsequent refresh can resume missing work. Films that TMDB cannot match are retried on each refresh, so **Refresh stale** can stay visible when they exist.
- Max runtime (Unlimited, 90 minutes, 2 hours or 3 hours) is passed to Gemini as a hard limit and enforced against TMDB runtimes. The hard limits are 105, 130 and 185 minutes, so films slightly over the nominal length are still allowed. Picks with no known runtime (for example when `TMDB_API_KEY` is unset) are kept.
- Recommendations are limited to the filtered candidates when a collection scope is selected. Worldwide individual movie picks are not checked against TMDB, so a film Gemini invents can slip through; films not in your import are labelled External Suggestion. At least three matching candidates are required for collection scopes except in Franchise Gap. The app derives each pick's source and links from the import.
- Posters and movie details (synopsis, runtime, genres, director, TMDB rating) are looked up by title and year on TMDB (when `TMDB_API_KEY` is set). Previously cached details are refreshed as needed for synopses; older Watch later entries retain their saved details until saved again. Rotten Tomatoes and Metascore scores come from OMDb (when `OMDB_API_KEY` is set). Watch-availability in Australia comes from Watchmode (when `WATCHMODE_API_KEY` is set) for picks not in your physical collection. Each of these is cached in the database. Watchmode's terms apply to its data. TMDB's and OMDb's terms apply to their data and images. TMDB's terms apply to its data and images.
- The dashboard loads details separately after recommendations arrive, with up to three lookups at a time. When a runtime limit is selected, each pick is shown after its runtime check; unknown runtimes are still allowed. If a details request fails, the pick remains available and a warning is shown. Watch later becomes available once a pick's details have finished loading.
- The candidate list, top 30 rated films, and your prompt are sent to Gemini when you request picks. Director Gap also sends the titles and years of your imported and RSS-synced watched history; Franchise Gap sends eligible TMDB franchise gaps and progress instead. Your API keys and full ZIP are not sent as prompt content. Google processes these requests under its applicable terms; paid-tier use can incur charges.
- For collection scopes, and for franchise picks in Franchise Gap, Gemini selects candidate IDs and the app restores the supplied titles, years and links. Invalid or duplicate selections are retried once; an additional Gemini request can incur charges on the paid tier.
- Timing log entries record prompt size and elapsed time for Gemini and movie details without including movie titles or prompts. If a request still fails, check the displayed error and container logs; a reverse proxy may also impose its own timeout.

The app is intended for a trusted private network. It has no login or rate limiting; protect it with authentication and HTTPS at your reverse proxy before exposing it publicly. `/health` is available for container health checks.
