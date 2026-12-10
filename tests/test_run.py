"""Tests for the two-pass structure of src/evaluation/run.py.

No API calls: retrieval and judging are replaced with fakes.
Pass 1 runs every system; pass 2 judges the union of their results once per judged
query; scoring then compares every system against that shared pool.
"""

import sqlite3

import pytest

from src.evaluation import run
from src.evaluation.query import EvalQuery
from src.evaluation.rescore import FROZEN_OUTPUTS, load_pools

QUERIES = [
    EvalQuery(id="J1", category="compound", query="sad but danceable", ground_truth_strategy="llm_judge"),
    EvalQuery(id="G1", category="genre", query="jazz", ground_truth_strategy="tag_match",
              ground_truth_tags=["jazz"]),
]
SYSTEM_OUTPUT = {"a": [1, 2], "b": [2, 3]}


def fake_run(name, query, k):
    return SYSTEM_OUTPUT[name][:k]


def test_union_is_judged_once_per_judged_query():
    rows = run.retrieve_all(QUERIES, ["a", "b"], k=10, run_fn=fake_run)
    calls = []
    run.judge_union(QUERIES, rows, k=10, judge_fn=lambda qid, text, ids: calls.append((qid, text, ids)))
    # one call, for the judged query only, with the union in first-seen order: a's [1, 2] then b's 3
    assert calls == [("J1", "sad but danceable", [1, 2, 3])]


def test_every_system_is_scored_against_the_shared_pool():
    # pool for J1: tracks 1 and 3 are grade 2, track 2 is grade 0. At k=2:
    # IDCG = 2/1 + 2/log2(3) = 2 + 1.2618595 = 3.2618595
    # a = [1, 2]: DCG = 2/1 + 0 = 2                -> NDCG = 2 / 3.2618595 = 0.6131472
    # b = [2, 3]: DCG = 0 + 2/log2(3) = 1.2618595  -> NDCG = 1.2618595 / 3.2618595 = 0.3868528
    rows = run.retrieve_all(QUERIES, ["a", "b"], k=10, run_fn=fake_run)
    run.score_rows(
        rows, QUERIES, pools={"J1": {1: 2, 2: 0, 3: 2}}, gold_sets={"G1": {1}}, rel_threshold=2, ks=(2,)
    )
    j1 = rows[0]["baseline_results"]
    assert j1["a"]["metrics"]["ndcg_at_2"] == pytest.approx(0.6131472)
    assert j1["b"]["metrics"]["ndcg_at_2"] == pytest.approx(0.3868528)
    # gold-set query: gold {1}; a = [1, 2] -> precision@2 = 1/2
    assert rows[1]["baseline_results"]["a"]["metrics"]["precision_at_2"] == pytest.approx(0.5)


def test_default_output_never_overwrites_frozen_results():
    out = run.default_output_dir()
    assert out.parent == run.OUTPUT_DIR / "runs"
    assert out.name not in FROZEN_OUTPUTS


def test_load_pools_can_filter_by_judge_model():
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE judge_cache (query_id TEXT, track_id INT, score INT, reasoning TEXT, model TEXT)")
    conn.executemany(
        "INSERT INTO judge_cache VALUES (?, ?, ?, ?, ?)",
        [("J1", 1, 2, "ok", "model-a"), ("J1", 2, 1, "ok", "model-b")],
    )
    pools, _ = load_pools(conn, model="model-a")
    assert pools == {"J1": {1: 2}}


def test_live_run_stops_if_a_judged_track_has_no_grade():
    # after pass 2 every track in a judged query's union must have a grade in the pool;
    # otherwise the run stops instead of writing a report with silent gaps
    rows = run.retrieve_all(QUERIES, ["a", "b"], k=10, run_fn=fake_run)
    run.require_complete_pools(rows, QUERIES, pools={"J1": {1: 2, 2: 0, 3: 1}}, k=10)  # complete: no error
    with pytest.raises(RuntimeError, match="J1.*3"):
        run.require_complete_pools(rows, QUERIES, pools={"J1": {1: 2, 2: 0}}, k=10)
