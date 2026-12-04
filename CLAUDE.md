# SoundRAG

Natural-language music retrieval over ~9,500 tracks: BM25 or dense (FAISS) retrieval, Claude re-ranking, Spotify ID resolution, served by FastAPI. Built as an MSc dissertation (QMUL, 2026). It is now being turned into a conference paper, so current work is about research correctness and reproducibility, not product features.

## Current phase

**Phase 1: correctness and hygiene.** Task list, with IDs and "done when" criteria: @docs/research/TASKS.md

Work only on tasks in the current phase unless I say otherwise. Tasks marked `(human)` are mine; never attempt them.

## Commands

| Command | What it does | Cost |
| --- | --- | --- |
| `pip install -r requirements-dev.txt` | Install everything (it includes `requirements.txt`). Fails until P1-H0 is done, see Gotchas | free |
| `pytest -q` | Run tests (exists once P1-M1 is done) | free |
| `python -m src.evaluation.rescore` | Recompute all metrics from saved runs (exists once P1-M3 is done) | free, no API calls |
| `python -m src.evaluation.baselines "sad indie about heartbreak" -k 5 --baseline all` | Compare systems on one query | a few Claude calls |
| `python -m src.evaluation.run --sample 10` | Live evaluation smoke test | paid API calls |
| `python -m src.evaluation.run` | Full live evaluation, long-running | paid: ask me first |
| `uvicorn src.api.main:app --reload --port 8000` | Run the API | one Claude call per request |

Corpus rebuild, in order: `src.corpus.seeds` → `src.corpus.enrich` → `src.corpus.enrich_artist` → `src.corpus.enrich_lyrics` → `src.embedding.synthesise` → `src.embedding.embed` (each run as `python -m ...`). It calls external APIs for hours. Never run it without asking.

## Architecture

```
src/corpus/        SQLite schema (db.py) and Last.fm / Genius / Wikipedia ingestion
src/embedding/     synthesise.py builds one text document per track; embed.py + index.py build a FAISS IndexFlatIP (exact search)
src/retrieval/     query.py: dense search over data/embeddings/corpus.faiss
src/generation/    Claude re-ranks the top 20 candidates (generate.py, prompt.py)
src/resolution/    spotify.py: RapidFuzz match to Spotify IDs, threshold 85
src/api/           FastAPI app and Pydantic schemas
src/evaluation/    query loading, baselines, LLM judge, metrics, runner
docs/evaluation/   queries.json: the 100 evaluation queries (5 categories x 20)
data/raw/          corpus.db, the working database (Git LFS)
data/evaluation/   saved runs: results.json, summary.json, significance.json
docs/research/     paper task list (TASKS.md)
docs/backlog/      production-upgrade backlog: out of scope until after paper submission
```

## Research rules

These matter more than anything else in this file.

- **Every number in the paper, README or docs comes from a committed script** that writes to `data/evaluation/`. Never type a result by hand; regenerate it.
- **Never change a metric without a test** whose expected value was computed by hand. Conventions: linear gain, log2 discount, precision divides by k (missing slots count as misses), NDCG's ideal ranking comes from all judged tracks for that query, strict relevance means grade 2.
- **Judged queries (compound, contextual) are scored against the pooled `judge_cache`** for that query, never against one system's own list.
- **`data/evaluation/results.json` is the frozen record of the dissertation runs.** Read it, never edit it. Write new outputs to new files.
- **LLM calls in experiments use `temperature=0`, a dated model snapshot, and a logged prompt version.** `generate.py` currently uses the alias `claude-sonnet-4-5`; that is a known Phase 2 task, not something to change in passing.
- **If a result looks surprising, stop and report it.** For example, if Random scores well, don't adjust anything to make it go away.

## Ask me before

- Running anything that calls a paid API at scale (full evaluation, judge runs, re-ingestion).
- Modifying `data/raw/corpus.db`, the FAISS index, or anything under `data/`.
- Rewriting git history, force-pushing, deleting branches, or changing Git LFS setup.
- Deciding anything under Open decisions below.

Never: commit `.env`, tokens or `.cache`; print secret values; commit lyrics text; put personal, supervisor or visa information in the repo.

## How I work

- **The approval loop:** plan → I approve the plan → make the changes → run the checks → explain what changed and why → stop and wait. Commit only after I reply "approved". Leave changes uncommitted until then.
- **Never push or open pull requests.** I review and push myself. Pushes are also blocked by `.claude/settings.json` and a git pre-push hook; don't try to work around either.
- One branch and one PR per task: `fix/`, `chore/`, `feat/`, `docs/`, `test/` prefixes, with matching commit prefixes (`fix: ...`).
- Tick the task's checkbox in `docs/research/TASKS.md` as part of the same change.
- Run `pytest -q` before every commit once tests exist.
- I'm using this project to learn. For each change, explain why in two or three sentences, not just what.

## Gotchas

- **No `__init__.py`** in most `src/` folders: run modules with `python -m` from the repo root. pytest needs `pythonpath = ["."]` in `pyproject.toml` (added in P1-M1).
- **`pip install -r requirements.txt` fails**: `tokenizers==` and `anthropic==` have no version, `spotipy` is commented out although `src/resolution/spotify.py` imports it, and `rapidfuzz` is missing (fixed in P1-H0).
- **`pip install .` fails**: `dependencies` in `pyproject.toml` is a string, and `packages.find` points inside `src/` although imports use `src.` (fixed in P1-H6).
- **`.env.example` is stale**: it mentions Ollama, mistral and `faiss.index`. The code reads `ANTHROPIC_API_KEY`, `LASTFM_API_KEY`, `LASTFM_API_SECRET`, `GENIUS_ACCESS_TOKEN`, `SPOTIFY_CLIENT_ID` and `SPOTIFY_CLIENT_SECRET`.
- **Spotipy writes a `.cache` token file** unless given a cache handler, and the `.gitignore` rule `.cache/` only matches directories, not that file (fixed in P1-H1 and P1-H2).
- **Docker doesn't work yet**: `dockerfile` (lowercase) has typos (`/opt/vrnv/bin`, `src.apu.main`), `docker-compose.yml` expects `Dockerfile`, and `/health` returns 500.
- **The README names files that don't exist**: `docs/architecture.md`, `data/evaluation/results.csv`, `src/evaluation/queries.py`, `src.corpus.enrich_artists`.
- **The evaluation asks the LLM for 10 of 20 candidates**; the dissertation text says 5. The code is the source of truth. Flag any mismatch you find rather than "fixing" either side.
- **Documents include a ~200-character lyrics excerpt** as their last line, and `corpus.db` holds full lyrics. Neither may be published (see P1-H8).

## Open decisions

These are mine. If a task depends on one, stop and ask.

- **Paper angle:** LLM-judge study, or query-type map on external queries. Decided after the corrected numbers exist.
- **Lyrics:** Option A (lyrics-free documents become the main configuration) or Option B (keep lyrics, publish a lyrics-free database with refetch instructions).
- **History cleanup:** keep the repo and ask GitHub Support to purge LFS objects, or delete and recreate.
- **Venue:** ISMIR 2027 or a RecSys 2027 short paper. Decided in March.

## Decided

(Move items here with the date when decided.)
