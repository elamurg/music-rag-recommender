"""Recompute every metric from saved runs, with no API calls.

Reads (never writes):
- data/evaluation/results.json   the frozen dissertation runs (retrieved ids per query and system)
- docs/evaluation/queries.json   ground-truth strategy, tags and reference artist per query
- data/raw/corpus.db             judge_cache grades and the tag/artist data for gold sets,
                                 opened read-only

Scoring:
- tag_match / similar_artists queries: against the gold set rebuilt from corpus.db
  (binary relevance), exactly as src.evaluation.query defines it.
- llm_judge queries: against the pooled judge_cache grades for that query, i.e. every
  track any system retrieved and the judge graded, never one system's own list.
  Rows where the judge failed (judge.py stored a placeholder 0) are excluded from the
  pool and listed in the output. Retrieved tracks with no grade count as gain 0 and are
  listed as warnings.
- Binary metrics on judged queries use grade >= --rel-threshold (2 = strict, 1 = lenient).

Writes one new JSON file (default data/evaluation/rescored_rel<threshold>.json) with
per-query metrics, per-system means with bootstrap CIs (overall and by category),
paired randomisation tests with Holm-adjusted p-values, and sanity-check counts.
It refuses to overwrite the frozen dissertation outputs.

Usage:
    python -m src.evaluation.rescore                    # strict
    python -m src.evaluation.rescore --rel-threshold 1  # lenient
"""

import argparse
import hashlib
import json
import sqlite3
import subprocess
import time
from collections import defaultdict
from pathlib import Path

from src.evaluation.metrics import compute_all_metrics
from src.evaluation.query import (
    QUERIES_PATH,
    get_relevant_tracks_by_similar_artists,
    get_relevant_tracks_by_tags,
)
from src.evaluation.stats import bootstrap_ci, holm, paired_randomisation_test

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_PATH = PROJECT_ROOT / "data" / "evaluation" / "results.json"
DB_PATH = PROJECT_ROOT / "data" / "raw" / "corpus.db"
OUTPUT_DIR = PROJECT_ROOT / "data" / "evaluation"
FROZEN_OUTPUTS = {"results.json", "summary.json", "significance.json", "results.csv"}

DEFAULT_KS = (5, 10)
# the same comparisons the dissertation tested (src/evaluation/run.py)
COMPARISONS = [
    ("rag", "dense"),
    ("rag", "bm25"),
    ("rag", "popularity"),
    ("rag", "random"),
    ("dense", "bm25"),
    ("dense", "popularity"),
]
DEFAULT_TEST_METRICS = ("ndcg_at_10", "precision_at_10")
SEED = 0
N_RESAMPLES = 10_000

# reasoning strings judge.py stores when it did not actually judge a track
JUDGE_FAILURE_PREFIXES = (
    "judge call failed",
    "judge response unparseable",
    "missing from judge response",
)


# ------------------------------------------------------------------- loading


def load_pools(
    conn: sqlite3.Connection, model: str | None = None
) -> tuple[dict[str, dict[int, int]], list[dict]]:
    """Return ({query_id: {track_id: grade}}, excluded failure placeholders).

    If model is given, only that judge model's grades are used. If not, every
    (query_id, track_id) must have exactly one grade; a pair graded by more than one
    model raises ValueError rather than letting row order pick the grade.
    """
    pools: dict[str, dict[int, int]] = defaultdict(dict)
    excluded = []
    sql = "SELECT query_id, track_id, score, reasoning FROM judge_cache"
    params: tuple = ()
    if model is not None:
        sql += " WHERE model = ?"
        params = (model,)
    rows = conn.execute(sql + " ORDER BY query_id, track_id", params).fetchall()
    for query_id, track_id, score, reasoning in rows:
        if (reasoning or "").startswith(JUDGE_FAILURE_PREFIXES):
            excluded.append({"query_id": query_id, "track_id": track_id})
            continue
        if track_id in pools[query_id]:
            raise ValueError(
                f"judge_cache has more than one grade for query {query_id}, track {track_id} "
                "(several judge models?); name the model to use"
            )
        pools[query_id][track_id] = score
    return dict(pools), excluded


def load_gold_sets(conn: sqlite3.Connection, queries: list[dict]) -> dict[str, set[int]]:
    """Rebuild gold sets for tag_match and similar_artists queries (same logic as run.py)."""
    conn.row_factory = sqlite3.Row  # the query.py helpers read rows by column name
    gold = {}
    for q in queries:
        if q["ground_truth_strategy"] == "tag_match":
            gold[q["id"]] = get_relevant_tracks_by_tags(q.get("ground_truth_tags", []), conn)
        elif q["ground_truth_strategy"] == "similar_artists":
            gold[q["id"]] = get_relevant_tracks_by_similar_artists(q.get("reference_artist"), conn)
    conn.row_factory = None
    return gold


# ------------------------------------------------------------------- scoring


def rescore_results(
    results: list[dict],
    strategies: dict[str, str],
    pools: dict[str, dict[int, int]],
    gold_sets: dict[str, set[int]],
    rel_threshold: float = 2,
    ks: tuple[int, ...] = DEFAULT_KS,
) -> dict:
    """Score every system on every query. Returns {"per_query": [...], "warnings": [...]}."""
    per_query = []
    warnings = []
    for row in results:
        qid = row["query_id"]
        strategy = strategies[qid]
        metrics_by_system = {}
        for system, out in row["baseline_results"].items():
            retrieved = out["retrieved_ids"]
            if strategy == "llm_judge":
                pool = pools.get(qid, {})
                for tid in retrieved[: max(ks)]:
                    if tid not in pool:
                        warnings.append({"query_id": qid, "baseline": system, "track_id": tid})
                metrics_by_system[system] = compute_all_metrics(
                    retrieved,
                    relevance_scores={t: float(g) for t, g in pool.items()},
                    ks=ks,
                    rel_threshold=rel_threshold,
                )
            else:
                metrics_by_system[system] = compute_all_metrics(
                    retrieved, relevant=gold_sets[qid], ks=ks
                )
        per_query.append(
            {"query_id": qid, "category": row["category"], "metrics": metrics_by_system}
        )
    return {"per_query": per_query, "warnings": warnings}


# --------------------------------------------------------------- aggregation


def _values(per_query, system, metric, category=None):
    return [
        q["metrics"][system][metric]
        for q in per_query
        if system in q["metrics"] and (category is None or q["category"] == category)
    ]


def aggregate(per_query: list[dict], systems: list[str], metric_names: list[str]) -> dict:
    """Mean and 95% bootstrap CI per system and metric, overall and by category."""

    def summarise(category):
        out = {}
        for system in systems:
            out[system] = {}
            for metric in metric_names:
                vals = _values(per_query, system, metric, category)
                low, high = bootstrap_ci(vals, n_resamples=N_RESAMPLES, seed=SEED)
                out[system][metric] = {
                    "mean": round(sum(vals) / len(vals), 4),
                    "ci95": [round(low, 4), round(high, 4)],
                    "n": len(vals),
                }
        return out

    categories = sorted({q["category"] for q in per_query})
    return {
        "overall": summarise(None),
        "by_category": {c: summarise(c) for c in categories},
    }


def _pairs(per_query, a, b, metric):
    """Per-query (a, b) values, only for queries where both systems were run."""
    both = [q["metrics"] for q in per_query if a in q["metrics"] and b in q["metrics"]]
    return [m[a][metric] for m in both], [m[b][metric] for m in both]


def significance(per_query: list[dict], test_metrics: tuple[str, ...]) -> list[dict]:
    """Paired randomisation tests over all queries; Holm across the tests that ran.

    A comparison is paired query by query, using only queries where both systems
    have results. A comparison with no such queries is recorded with a note and
    left out of the Holm family.
    """
    tests = []
    for metric in test_metrics:
        for a, b in COMPARISONS:
            va, vb = _pairs(per_query, a, b, metric)
            test = {"comparison": f"{a} vs {b}", "metric": metric, "n_pairs": len(va)}
            if not va:
                test["note"] = "not tested: no query has results for both systems"
            else:
                test.update({
                    "mean_a": round(sum(va) / len(va), 4),
                    "mean_b": round(sum(vb) / len(vb), 4),
                    "p_value": paired_randomisation_test(va, vb, n_resamples=N_RESAMPLES, seed=SEED),
                })
            tests.append(test)
    ran = [t for t in tests if "p_value" in t]
    for t, p_adj in zip(ran, holm([t["p_value"] for t in ran])):
        t["p_value"] = round(t["p_value"], 6)
        t["p_holm"] = round(p_adj, 6)
        t["significant_at_0.05_holm"] = p_adj < 0.05
    return tests


# ---------------------------------------------------------------------- main


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute metrics from saved runs (no API calls).")
    parser.add_argument("--rel-threshold", type=float, default=2,
                        help="grade counted as relevant on judged queries: 2 strict (default), 1 lenient")
    parser.add_argument("--results", type=Path, default=RESULTS_PATH, help="saved runs to rescore")
    parser.add_argument("--db", type=Path, default=DB_PATH, help="corpus database (opened read-only)")
    parser.add_argument("--judge-model", default=None,
                        help="judge model whose grades to use (required if judge_cache holds several)")
    parser.add_argument("--output", type=Path, default=None,
                        help="output file (default data/evaluation/rescored_rel<threshold>.json)")
    args = parser.parse_args()

    threshold_label = f"{args.rel_threshold:g}"
    output = args.output or OUTPUT_DIR / f"rescored_rel{threshold_label}.json"
    if output.resolve().parent == OUTPUT_DIR.resolve() and output.name in FROZEN_OUTPUTS:
        raise SystemExit(f"refusing to overwrite frozen dissertation output {output.name}")

    saved = json.loads(args.results.read_text())
    queries = json.loads(QUERIES_PATH.read_text())["queries"]
    strategies = {q["id"]: q["ground_truth_strategy"] for q in queries}

    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    try:
        judge_models = [r[0] for r in conn.execute("SELECT DISTINCT model FROM judge_cache ORDER BY 1")]
        judge_model = args.judge_model
        if judge_model is None:
            if len(judge_models) > 1:
                raise SystemExit(f"judge_cache holds grades from several models {judge_models}; "
                                 "choose one with --judge-model")
            judge_model = judge_models[0] if judge_models else None
        elif judge_model not in judge_models:
            raise SystemExit(f"--judge-model {judge_model!r} not in judge_cache (has {judge_models})")
        pools, excluded = load_pools(conn, model=judge_model)
        gold_sets = load_gold_sets(conn, queries)
    finally:
        conn.close()

    results = saved["results"]
    systems = list(results[0]["baseline_results"])
    scored = rescore_results(results, strategies, pools, gold_sets, args.rel_threshold, DEFAULT_KS)
    per_query = scored["per_query"]
    metric_names = list(per_query[0]["metrics"][systems[0]])

    # sanity checks
    gold_size_mismatches = []
    for row in results:
        saved_size = (row["baseline_results"][systems[0]].get("metrics") or {}).get("_gold_set_size")
        qid = row["query_id"]
        if saved_size is not None and len(gold_sets.get(qid, ())) != saved_size:
            gold_size_mismatches.append(
                {"query_id": qid, "saved": saved_size, "rebuilt": len(gold_sets.get(qid, ()))}
            )
    short_lists = {
        s: sum(len(r["baseline_results"][s]["retrieved_ids"]) < max(DEFAULT_KS) for r in results)
        for s in systems
    }

    report = {
        "meta": {
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "script": "src/evaluation/rescore.py",
            "git_commit": _git_commit(),
            "source_results": str(args.results.relative_to(PROJECT_ROOT))
            if args.results.is_relative_to(PROJECT_ROOT) else str(args.results),
            "source_results_sha256": _sha256(args.results),
            "source_run_meta": saved.get("meta"),
            "judge_models_in_cache": judge_models,
            "judge_model_used": judge_model,
            "rel_threshold": args.rel_threshold,
            "ks": list(DEFAULT_KS),
            "bootstrap": {"n_resamples": N_RESAMPLES, "seed": SEED, "ci": 0.95},
            "randomisation_test": {"n_resamples": N_RESAMPLES, "seed": SEED, "two_sided": True,
                                   "multiple_comparisons": "holm"},
        },
        "sanity": {
            "unjudged_retrieved_tracks": len(scored["warnings"]),
            "judge_failure_rows_excluded": len(excluded),
            "gold_set_size_mismatches": gold_size_mismatches,
            "queries_with_fewer_than_k_results": short_lists,
        },
        "aggregates": aggregate(per_query, systems, metric_names),
        "significance": significance(per_query, DEFAULT_TEST_METRICS),
        "warnings": {"unjudged_retrieved_tracks": scored["warnings"],
                     "judge_failure_rows_excluded": excluded},
        "per_query": per_query,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))

    print(f"rel_threshold={threshold_label}  ->  {output}")
    print(f"unjudged retrieved tracks: {len(scored['warnings'])}   "
          f"judge failure rows excluded: {len(excluded)}   "
          f"gold-set size mismatches: {len(gold_size_mismatches)}")
    print(f"\n{'system':<11}" + "".join(f"{m:>16}" for m in ("precision_at_10", "ndcg_at_5", "ndcg_at_10", "mrr")))
    for s in systems:
        o = report["aggregates"]["overall"][s]
        print(f"{s:<11}" + "".join(f"{o[m]['mean']:>16.4f}" for m in ("precision_at_10", "ndcg_at_5", "ndcg_at_10", "mrr")))


if __name__ == "__main__":
    main()
