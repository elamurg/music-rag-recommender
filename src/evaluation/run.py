"""Live evaluation: run every baseline on every query, judge, score, and save.

Two passes, so every system is scored against the same relevance judgments:

1. Retrieve: run every baseline on every query (pass1_runs.json is saved straight
   away, so a later judge failure doesn't lose paid retrieval calls).
2. Judge: for each llm_judge query, judge the union of all baselines' top-k tracks
   once. Grades are cached in judge_cache; judge.py raises on any failure rather than
   recording 0.
Then score: llm_judge queries against the pooled judge_cache grades for that query,
tag_match / similar_artists queries against their gold sets. Scoring, aggregation and
significance use the same code as src.evaluation.rescore, so a live run and a later
rescore of its results.json agree.

Outputs go to a new folder, data/evaluation/runs/<UTC timestamp>/ (or --output-dir).
The dissertation outputs directly in data/evaluation/ are frozen and never written.
- pass1_runs.json   retrieved ids only, written right after pass 1
- results.json      per-query per-baseline retrieved_ids + metrics (same layout as before)
- results.csv       flat rows for pandas/Excel
- summary.json      per-baseline means with 95% bootstrap CIs, overall and by category
- significance.json paired randomisation tests with Holm-adjusted p-values
"""
import csv
import json
import sqlite3
import time
from pathlib import Path
from typing import Callable

from tqdm import tqdm

from src.evaluation.baselines import BASELINES, run_baseline
from src.evaluation.judge import JUDGE_MODEL, judge_recommendations
from src.evaluation.query import EvalQuery, get_relevant_tracks, load_queries
from src.evaluation.rescore import (
    DB_PATH,
    DEFAULT_TEST_METRICS,
    FROZEN_OUTPUTS,
    aggregate,
    load_pools,
    rescore_results,
    significance,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "evaluation"

DEFAULT_K = 10
DEFAULT_KS = (5, 10)  # metric k values


def default_output_dir() -> Path:
    """A new, timestamped folder for this run; never the frozen data/evaluation/ files."""
    return OUTPUT_DIR / "runs" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


# -------------------------------------------------------------- pass 1


def retrieve_all(
    queries: list[EvalQuery],
    baseline_names: list[str],
    k: int = DEFAULT_K,
    run_fn: Callable[[str, str, int], list[int]] = run_baseline,
) -> list[dict]:
    """Run every baseline on every query. No judging, no scoring."""
    rows = []
    with tqdm(total=len(queries) * len(baseline_names), desc="pass 1: retrieve") as pbar:
        for query in queries:
            baseline_results = {}
            for name in baseline_names:
                baseline_results[name] = {"retrieved_ids": run_fn(name, query.query, k)}
                pbar.set_postfix(query=query.id, baseline=name)
                pbar.update(1)
            rows.append({
                "query_id": query.id,
                "category": query.category,
                "query": query.query,
                "baseline_results": baseline_results,
            })
    return rows


# -------------------------------------------------------------- pass 2


def judge_union(
    queries: list[EvalQuery],
    rows: list[dict],
    k: int = DEFAULT_K,
    judge_fn: Callable[[str, str, list[int]], object] = judge_recommendations,
) -> None:
    """Judge the union of every baseline's top-k once per llm_judge query.

    Grades land in judge_cache (the judge caches them); errors propagate.
    """
    for row in tqdm(_judged_rows(queries, rows), desc="pass 2: judge union"):
        judge_fn(row["query_id"], row["query"], _union(row, k))


def _judged_rows(queries: list[EvalQuery], rows: list[dict]) -> list[dict]:
    by_id = {q.id: q for q in queries}
    return [r for r in rows if by_id[r["query_id"]].ground_truth_strategy == "llm_judge"]


def _union(row: dict, k: int) -> list[int]:
    """Every baseline's top-k for one query, deduplicated in first-seen order."""
    union: list[int] = []
    for out in row["baseline_results"].values():
        for tid in out["retrieved_ids"][:k]:
            if tid not in union:
                union.append(tid)
    return union


def require_complete_pools(
    rows: list[dict], queries: list[EvalQuery], pools: dict[str, dict[int, int]], k: int = DEFAULT_K
) -> None:
    """Stop the run if any judged query's union has a track without a grade.

    After pass 2 this should never happen; if it does, the report would silently score
    those tracks as 0, so raise instead.
    """
    missing = {}
    for row in _judged_rows(queries, rows):
        pool = pools.get(row["query_id"], {})
        gaps = [tid for tid in _union(row, k) if tid not in pool]
        if gaps:
            missing[row["query_id"]] = gaps
    if missing:
        raise RuntimeError(f"judged tracks without a grade after pass 2: {missing}")


# ------------------------------------------------------------- scoring


def score_rows(
    rows: list[dict],
    queries: list[EvalQuery],
    pools: dict[str, dict[int, int]],
    gold_sets: dict[str, set[int]],
    rel_threshold: float = 2,
    ks: tuple[int, ...] = DEFAULT_KS,
) -> list[dict]:
    """Attach metrics to every (query, baseline) in place, using rescore's scoring."""
    strategies = {q.id: q.ground_truth_strategy for q in queries}
    scored = rescore_results(rows, strategies, pools, gold_sets, rel_threshold, ks)
    for row, scored_row in zip(rows, scored["per_query"]):
        for name, metrics in scored_row["metrics"].items():
            row["baseline_results"][name]["metrics"] = metrics
            if row["query_id"] in gold_sets:
                metrics["_gold_set_size"] = len(gold_sets[row["query_id"]])
    return scored["warnings"]


def load_pools_for_run(queries: list[EvalQuery]) -> dict[str, dict[int, int]]:
    """Pooled judge_cache grades (current judge model) for this run's judged queries."""
    judged_ids = {q.id for q in queries if q.ground_truth_strategy == "llm_judge"}
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    try:
        pools, _ = load_pools(conn, model=JUDGE_MODEL)
    finally:
        conn.close()
    return {qid: pool for qid, pool in pools.items() if qid in judged_ids}


# -------------------------------------------------------------- output


def check_output_dir(out_dir: Path) -> None:
    """Refuse the frozen dissertation folder, or any folder that already holds results."""
    if out_dir.resolve() == OUTPUT_DIR.resolve():
        raise SystemExit(f"refusing to write into {OUTPUT_DIR}: its {sorted(FROZEN_OUTPUTS)} are frozen")
    if (out_dir / "results.json").exists():
        raise SystemExit(f"{out_dir} already holds a results.json; choose a new --output-dir")


def save_results(out_dir: Path, rows, per_query, summary, tests, warnings, meta) -> None:
    check_output_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "results.json").write_text(json.dumps({"meta": meta, "results": rows}, indent=2))
    (out_dir / "summary.json").write_text(
        json.dumps({"meta": meta, "aggregates": summary, "unjudged_retrieved_tracks": warnings}, indent=2)
    )
    (out_dir / "significance.json").write_text(json.dumps({"meta": meta, "tests": tests}, indent=2))

    metric_names = list(per_query[0]["metrics"][next(iter(per_query[0]["metrics"]))])
    with open(out_dir / "results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["query_id", "category", "baseline"] + metric_names)
        for q in per_query:
            for name, m in q["metrics"].items():
                writer.writerow([q["query_id"], q["category"], name] + [m[k] for k in metric_names])
    print(f"\nResults saved to {out_dir}/")


def print_summary(summary: dict, tests: list[dict]) -> None:
    display = ["precision_at_5", "precision_at_10", "ndcg_at_5", "ndcg_at_10", "mrr"]
    print("\n" + "=" * 78 + "\nOVERALL (mean across queries)\n" + "=" * 78)
    print(f"{'baseline':<12}" + "".join(f"{m:>16}" for m in display))
    for name, metrics in summary["overall"].items():
        print(f"{name:<12}" + "".join(f"{metrics[m]['mean']:>16.4f}" for m in display))

    print("\n" + "=" * 78 + "\nSIGNIFICANCE (paired randomisation test, Holm-adjusted)\n" + "=" * 78)
    for t in tests:
        if "note" in t:
            print(f"{t['metric']:<16}{t['comparison']:<22}{t['note']}")
            continue
        sig = "YES" if t["significant_at_0.05_holm"] else "no"
        print(f"{t['metric']:<16}{t['comparison']:<22}{t['mean_a']:>8.4f}{t['mean_b']:>8.4f}"
              f"  p={t['p_value']:.4f}  p_holm={t['p_holm']:.4f}  {sig}")


# ---------------------------------------------------------------- main


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", type=int, help="Evaluate only N random queries (smoke test)")
    parser.add_argument("--category", help="Only queries in this category (genre/mood/compound/reference/contextual)")
    parser.add_argument("--skip-baselines", nargs="+", default=[], help="Baselines to skip")
    parser.add_argument("--skip-judge", action="store_true", help="Skip LLM-judged (subjective) queries, objective only")
    parser.add_argument("-k", type=int, default=DEFAULT_K, help=f"Top-k results per baseline (default {DEFAULT_K})")
    parser.add_argument("--rel-threshold", type=float, default=2,
                        help="grade counted as relevant on judged queries: 2 strict (default), 1 lenient")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="where to save (default data/evaluation/runs/<UTC timestamp>/)")
    args = parser.parse_args()

    queries = load_queries()
    if args.category:
        queries = [q for q in queries if q.category == args.category]
    if args.sample:
        import random
        random.seed(42)
        queries = random.sample(queries, min(args.sample, len(queries)))
    if args.skip_judge:
        queries = [q for q in queries if q.ground_truth_strategy != "llm_judge"]

    baseline_names = [b for b in BASELINES if b not in args.skip_baselines]
    out_dir = args.output_dir or default_output_dir()
    check_output_dir(out_dir)  # before anything is written or paid for

    print("\nEvaluation configuration:")
    print(f"  Queries:   {len(queries)}")
    print(f"  Baselines: {baseline_names}")
    print(f"  k:         {args.k}")
    print(f"  Judge:     {JUDGE_MODEL if not args.skip_judge else 'skipped'}")
    print(f"  Output:    {out_dir}")

    start = time.time()
    rows = retrieve_all(queries, baseline_names, k=args.k)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pass1_runs.json").write_text(json.dumps(rows, indent=2))

    judge_union(queries, rows, k=args.k)

    gold_sets = {}
    for q in queries:
        relevant = get_relevant_tracks(q)
        if relevant is not None:
            gold_sets[q.id] = relevant
    pools = load_pools_for_run(queries)
    require_complete_pools(rows, queries, pools, k=args.k)
    warnings = score_rows(rows, queries, pools, gold_sets, args.rel_threshold, DEFAULT_KS)
    elapsed = time.time() - start

    per_query = [
        {"query_id": r["query_id"], "category": r["category"],
         "metrics": {n: {k: v for k, v in o["metrics"].items() if not k.startswith("_")}
                     for n, o in r["baseline_results"].items()}}
        for r in rows
    ]
    metric_names = list(per_query[0]["metrics"][baseline_names[0]])
    summary = aggregate(per_query, baseline_names, metric_names)
    tests = significance(per_query, DEFAULT_TEST_METRICS)

    meta = {
        "run_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_queries": len(queries),
        "baselines": baseline_names,
        "k": args.k,
        "judge_model": JUDGE_MODEL if not args.skip_judge else None,
        "rel_threshold": args.rel_threshold,
        "elapsed_seconds": round(elapsed, 1),
    }
    print(f"\nEvaluation complete in {elapsed:.0f}s; unjudged retrieved tracks: {len(warnings)}")
    save_results(out_dir, rows, per_query, summary, tests, warnings, meta)
    print_summary(summary, tests)


if __name__ == "__main__":
    main()
