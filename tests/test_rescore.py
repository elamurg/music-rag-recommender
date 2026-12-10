"""Tests for src/evaluation/stats.py and src/evaluation/rescore.py.

Expected values are computed by hand; the arithmetic is in the comments.
log2(3) = 1.5849625, so 1/log2(3) = 0.6309298 and 2/log2(3) = 1.2618595.
"""

import sqlite3

import pytest

from src.evaluation.rescore import load_pools, rescore_results, significance
from src.evaluation.stats import bootstrap_ci, holm, paired_randomisation_test

# -------------------------------------------------------------------- stats


def test_randomisation_test_exact_p_value():
    # diffs a - b = [1, 1, 1]; observed mean diff = 1.
    # All 2^3 = 8 sign flips: only (+,+,+) and (-,-,-) give |mean| >= 1 -> p = 2/8
    assert paired_randomisation_test([2, 2, 2], [1, 1, 1]) == pytest.approx(0.25)
    # identical systems: every flip gives |mean| = 0 >= 0 -> p = 1
    assert paired_randomisation_test([0.3, 0.5], [0.3, 0.5]) == pytest.approx(1.0)


def test_bootstrap_ci():
    # every resample of a constant list has the same mean
    assert bootstrap_ci([0.5] * 10) == pytest.approx((0.5, 0.5))
    # interval brackets the sample mean (0.5) and stays inside [0, 1]
    low, high = bootstrap_ci([0, 1] * 20, seed=1)
    assert 0.0 <= low < 0.5 < high <= 1.0


def test_holm_adjustment():
    # p = [0.01, 0.04, 0.03], m = 3. Sorted: 0.01 x 3 = 0.03; 0.03 x 2 = 0.06;
    # 0.04 x 1 = 0.04, raised to 0.06 to keep the sequence non-decreasing.
    # Back in the original order: [0.03, 0.06, 0.06]
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


# ------------------------------------------------------------------ rescore


def _row(qid, category, **systems):
    return {
        "query_id": qid,
        "category": category,
        "baseline_results": {name: {"retrieved_ids": ids} for name, ids in systems.items()},
    }


def test_judged_query_scored_against_pool_not_own_list():
    # pool for J1: tracks 1, 2 and 4 are grade 2, track 3 is grade 0.
    # system "a" returned [1, 3]. At k=2:
    #   DCG  = 2/1 + 0/log2(3) = 2
    #   IDCG = best two pooled grades [2, 2] = 2 + 1.2618595 = 3.2618595
    #   NDCG = 2 / 3.2618595 = 0.6131471   (against its own list it would be 1.0)
    #   strict precision@2 = 1/2 (only track 1 is grade 2)
    out = rescore_results(
        [_row("J1", "compound", a=[1, 3])],
        strategies={"J1": "llm_judge"},
        pools={"J1": {1: 2, 2: 2, 3: 0, 4: 2}},
        gold_sets={},
        rel_threshold=2,
        ks=(2,),
    )
    m = out["per_query"][0]["metrics"]["a"]
    assert m["ndcg_at_2"] == pytest.approx(0.6131471)
    assert m["precision_at_2"] == pytest.approx(0.5)
    assert out["warnings"] == []


def test_lenient_threshold_counts_grade_1_as_relevant():
    # pool: track 1 is grade 1, track 2 is grade 2; system returned [1, 2]
    # strict (>= 2): precision@2 = 1/2; lenient (>= 1): precision@2 = 2/2
    # NDCG is threshold-independent: DCG = 1 + 1.2618595 = 2.2618595,
    # IDCG = 2 + 0.6309298 = 2.6309298, NDCG = 0.8597187
    kwargs = dict(
        strategies={"J1": "llm_judge"}, pools={"J1": {1: 1, 2: 2}}, gold_sets={}, ks=(2,)
    )
    rows = [_row("J1", "contextual", a=[1, 2])]
    strict = rescore_results(rows, rel_threshold=2, **kwargs)["per_query"][0]["metrics"]["a"]
    lenient = rescore_results(rows, rel_threshold=1, **kwargs)["per_query"][0]["metrics"]["a"]
    assert strict["precision_at_2"] == pytest.approx(0.5)
    assert lenient["precision_at_2"] == pytest.approx(1.0)
    assert strict["ndcg_at_2"] == pytest.approx(0.8597187)
    assert lenient["ndcg_at_2"] == pytest.approx(0.8597187)


def test_unjudged_retrieved_tracks_are_reported_and_score_zero():
    # track 99 has no grade in the pool: it is reported, and counts as gain 0.
    # k=2: DCG = 2/1 + 0 = 2; IDCG = 2; NDCG = 1.0
    out = rescore_results(
        [_row("J1", "compound", a=[1, 99])],
        strategies={"J1": "llm_judge"},
        pools={"J1": {1: 2}},
        gold_sets={},
        rel_threshold=2,
        ks=(2,),
    )
    assert out["warnings"] == [{"query_id": "J1", "baseline": "a", "track_id": 99}]
    assert out["per_query"][0]["metrics"]["a"]["ndcg_at_2"] == pytest.approx(1.0)


def test_gold_set_query_uses_gold_set():
    # gold set {1, 2, 3}; system returned [1, 5]. At k=2 (binary relevance):
    #   precision@2 = 1/2; recall@2 = 1/3
    #   DCG = 1/1 = 1; IDCG = 1 + 0.6309298 = 1.6309298; NDCG = 0.6131471
    out = rescore_results(
        [_row("G1", "genre", a=[1, 5])],
        strategies={"G1": "tag_match"},
        pools={},
        gold_sets={"G1": {1, 2, 3}},
        rel_threshold=2,
        ks=(2,),
    )
    m = out["per_query"][0]["metrics"]["a"]
    assert m["precision_at_2"] == pytest.approx(0.5)
    assert m["recall_at_2"] == pytest.approx(1 / 3)
    assert m["ndcg_at_2"] == pytest.approx(0.6131471)


def test_load_pools_excludes_judge_failure_placeholders():
    # judge.py stores score 0 when the API call fails; those rows are not judgments
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE judge_cache (query_id TEXT, track_id INT, score INT, reasoning TEXT)")
    conn.executemany(
        "INSERT INTO judge_cache VALUES (?, ?, ?, ?)",
        [
            ("J1", 1, 2, "fits the mood"),
            ("J1", 2, 0, "judge call failed: timeout"),
            ("J1", 3, 0, "judge response unparseable"),
            ("J1", 4, 0, "missing from judge response"),
            ("J2", 5, 1, "partly fits"),
        ],
    )
    pools, excluded = load_pools(conn)
    assert pools == {"J1": {1: 2}, "J2": {5: 1}}
    assert excluded == [
        {"query_id": "J1", "track_id": 2},
        {"query_id": "J1", "track_id": 3},
        {"query_id": "J1", "track_id": 4},
    ]


def test_load_pools_rejects_a_pair_graded_by_two_models():
    # without a named model, two grades for the same (query, track) would make the
    # surviving grade depend on row order, so loading must stop instead
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE judge_cache (query_id TEXT, track_id INT, score INT, reasoning TEXT, model TEXT)")
    conn.executemany(
        "INSERT INTO judge_cache VALUES (?, ?, ?, ?, ?)",
        [("J1", 1, 2, "ok", "model-a"), ("J1", 1, 0, "ok", "model-b")],
    )
    with pytest.raises(ValueError, match="J1"):
        load_pools(conn)
    assert load_pools(conn, model="model-b")[0] == {"J1": {1: 0}}


# ------------------------------------------------------------ significance


def test_significance_skips_systems_missing_from_the_run():
    # the saved run has only rag and dense (e.g. --skip-baselines random popularity bm25),
    # and query Q3 has no dense result at all.
    # rag vs dense pairs only Q1 and Q2: diffs = [1, 1]; all 2^2 = 4 sign flips:
    # only (+,+) and (-,-) reach |mean| >= 1 -> p = 2/4 = 0.5.
    # It is the only test that runs, so Holm over a family of one leaves p unchanged.
    per_query = [
        {"query_id": "Q1", "category": "genre", "metrics": {"rag": {"ndcg_at_10": 1.0}, "dense": {"ndcg_at_10": 0.0}}},
        {"query_id": "Q2", "category": "genre", "metrics": {"rag": {"ndcg_at_10": 1.0}, "dense": {"ndcg_at_10": 0.0}}},
        {"query_id": "Q3", "category": "genre", "metrics": {"rag": {"ndcg_at_10": 0.2}}},
    ]
    tests = {t["comparison"]: t for t in significance(per_query, ("ndcg_at_10",))}
    assert tests["rag vs dense"]["n_pairs"] == 2
    assert tests["rag vs dense"]["p_value"] == pytest.approx(0.5)
    assert tests["rag vs dense"]["p_holm"] == pytest.approx(0.5)
    assert tests["rag vs random"]["n_pairs"] == 0
    assert "p_value" not in tests["rag vs random"]
    assert tests["rag vs random"]["note"]
