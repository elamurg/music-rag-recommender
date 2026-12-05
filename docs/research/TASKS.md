# Paper tasks

Working task list for turning SoundRAG into a conference paper. Claude Code ticks boxes as tasks are completed; Ela moves phases forward and records decisions in `CLAUDE.md`.

`(human)` = Ela does this, not Claude Code. `(paid)` = calls a paid API: ask before running.

## Phase 1: correctness and hygiene (current)

### Hygiene: branch `chore/hygiene`

- [x] **P1-H0** Make `requirements.txt` installable: pin `tokenizers` and `anthropic` to the versions in the current environment (`pip show tokenizers anthropic`), so the pins match what produced the results; uncomment `spotipy`; add `rapidfuzz` at its installed version. List packages nothing in `src/` imports (e.g. `ollama`, `langchain-openai`, `implicit`) and ask before removing them.
  Done when: `pip install --dry-run -r requirements-dev.txt` succeeds.
- [x] **P1-H1** Pass `cache_handler=MemoryCacheHandler()` to `SpotifyClientCredentials` in `src/resolution/spotify.py`.
  Done when: running a resolution leaves no `.cache` file in the repo root.
- [x] **P1-H2** `git rm --cached .cache`; change the `.gitignore` line `.cache/` to `.cache`.
  Done when: `git check-ignore -v .cache` prints the matching rule.
- [x] **P1-H3** `src/smoke_test.py` prints whether each key is set, never its value.
  Done when: no key value appears in its output.
- [ ] **P1-H4** (human) Rotate the Spotify client secret and update `.env`.
- [x] **P1-H5** Add `LICENSE` (MIT, matching `pyproject.toml`) and `CITATION.cff`.
- [ ] **P1-H6** Fix `pyproject.toml`: replace `dependencies = "requirements.txt"` with `dynamic = ["dependencies"]` plus `[tool.setuptools.dynamic] dependencies = { file = ["requirements.txt"] }`; set `packages.find` to `where = ["."]`, `include = ["src*"]`; `authors = [{ name = "Ela Murgelj" }]`; `license = { text = "MIT" }`. Update `.env.example` to the variables the code reads. Depends on P1-H0.
  Done when: `pip install --no-deps --dry-run .` succeeds (verified to work with these exact changes once P1-H0 is done).
- [ ] **P1-H7** Add a data statement to the README: sources (Last.fm, Genius, Wikipedia), collection dates, that lyrics are not redistributed, and Wikipedia's CC BY-SA licence.

### Metric correction: branch `fix/metrics`

- [ ] **P1-M1** Add `tests/__init__.py`, `tests/test_metrics.py` with hand-computed expected values, and `[tool.pytest.ini_options] pythonpath = ["."]`, `testpaths = ["tests"]` in `pyproject.toml`.
  Done when: the tests run, and fail against the current `metrics.py` (expected: 9 of 11 fail).
- [ ] **P1-M2** Fix `src/evaluation/metrics.py`: `_dcg` sums every rank (its `return` was inside the loop); `precision_at_k` divides by k; `compute_all_metrics` derives the relevant set from grades with an explicit `rel_threshold`. Document the conventions in the module docstring.
  Done when: all metric tests pass, including the cross-check against `ranx`.
- [ ] **P1-M3** Add `src/evaluation/stats.py` (paired randomisation test, bootstrap CI, Holm) and `src/evaluation/rescore.py` (recompute from `results.json` + `judge_cache`, pooled per query, no API calls), with `tests/test_rescore.py`.
  Done when: `pytest -q` shows 16 passed.
- [ ] **P1-M4** Run `python -m src.evaluation.rescore` (strict) and `--rel-threshold 1` (lenient). Commit the outputs as new files. Report the sanity checks:
  NDCG@5 ≠ NDCG@10 somewhere; compound and contextual precision is non-zero; zero (or explained) unjudged-track warnings; Random near the bottom in every category; system order stable between strict and lenient.
  Done when: Ela has seen the report. Do not edit any docs with the new numbers yet.
- [ ] **P1-M5** Restructure `src/evaluation/run.py` into two passes (run all systems → judge the union once → score each against the pool). Make `judge.py` raise on API or parse failures instead of scoring 0.
- [ ] **P1-M6** Add `.github/workflows/tests.yml` running `pip install pytest numpy ranx` and `pytest -q` on push and pull request.
- [ ] **P1-M7** In `docs/backlog/backlog.md`, change SR-02's acceptance from "reproduces NDCG@10 0.875" to "hand-computed tests pass and results agree with ranx".

### Release prep (after the lyrics decision)

- [ ] **P1-H8** Add `scripts/make_release_db.py`: copy the database, null `lyrics.lyrics_text` and `judge_cache.reasoning`, strip the final `Lyrics:` line from every document, verify none remain, then `VACUUM`. Never touch the working database.
  Done when: tested on a small mock database, with no lyric text left in the file's bytes.
- [ ] **P1-H9** (human) Rewrite history with `git filter-repo` to remove `.cache`, `data/raw/corpus.db` and `data/embeddings/corpus.faiss`, then handle the LFS objects per the History cleanup decision.

## Phase 2: evaluation redesign (after corrected numbers and the angle decision)

- [ ] **P2-E1** Pooled judging for every category; export judgments in TREC qrels format to a committed file.
- [ ] **P2-E2** Add a prompt version to the `judge_cache` key; export the cache to a committed file so results don't depend on the database.
- [ ] **P2-E3** Seed the Random baseline (currently `seed=None`) and average over several seeds.
- [ ] **P2-E4** Pin dated snapshots for the generator and the judge; `temperature=0`; write both into results metadata.
- [ ] **P2-E5** Config-driven runner: retriever (bm25, dense, hybrid) × re-ranker (none, cross-encoder, LLM) × candidate depth, replacing the five hard-coded baselines.
- [ ] **P2-E6** New configurations: BM25 + LLM re-rank, hybrid with reciprocal rank fusion (with and without re-rank), cross-encoder re-rank (`ms-marco-MiniLM`), and a BGE or E5 embedding model.
- [ ] **P2-E7** Every system returns exactly k tracks; log how often the LLM returned fewer and how often the fallback fired.
- [ ] **P2-E8** Log per-query latency, token counts and cost per configuration.
- [ ] **P2-E9** One script that turns saved results into every table and figure for the paper.

## Phase 3: experiments (scope depends on the angle decision)

- [ ] **P3-X1** Export a blinded annotation sheet (pooled top 10, system identity hidden) for about 30 queries; import human labels; compute Cohen's kappa and judge-to-human agreement.
- [ ] **P3-X2** Second judge from a different model family; compare system rankings by judge.
- [ ] **P3-X3** MusicSem: first measure how many of its songs can be matched to the corpus (report back before importing anything).
- [ ] **P3-X4** Leakage ablation: documents without the tag lines.
- [ ] **P3-X5** Memory ablation: titles and artists masked in the re-ranking prompt.
- [ ] **P3-X6** Three repeated runs of each LLM configuration; report the spread.
- [ ] **P3-X7** Candidate depth 20 / 50 / 100: recall at each depth.
- [ ] **P3-X8** Popularity: listener counts of promoted tracks versus the candidate pool.

## Phase 4: release

- [ ] **P4-R1** Fix Docker: rename to `Dockerfile`, fix the typos, `/health` returns all fields.
- [ ] **P4-R2** Rewrite the README for researchers; remove the examiner note and student number; fix references to missing files.
- [ ] **P4-R3** Lock file with exact dependency versions.
- [ ] **P4-R4** `make reproduce`: rebuilds every table offline from committed judgments and saved outputs.
- [ ] **P4-R5** (human) Tag the paper commit; archive on Zenodo; host the release database and index there.

## Out of scope until after submission

The production backlog in `docs/backlog/backlog.md` (pgvector, Postgres, LangGraph, deployment), except its Sprint 0.
