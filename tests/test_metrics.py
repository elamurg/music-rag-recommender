"""Tests for src/evaluation/metrics.py.

Every expected value below was computed by hand; the arithmetic is written out
next to each one so it can be checked without running anything.

Conventions (from CLAUDE.md, "Research rules"):
- linear gain: a track's gain is its grade (0, 1 or 2)
- log2 discount: the item at rank r (1-based) is divided by log2(r + 1)
- precision divides by k: missing slots in a short list count as misses
- NDCG's ideal ranking comes from all judged tracks for the query,
  not only the ones the system retrieved
- strict relevance means grade 2; lenient relevance means grade >= 1

Useful logs: log2(2) = 1, log2(3) = 1.5849625, log2(4) = 2,
log2(5) = 2.3219281, log2(8) = 3.
"""

import pytest

from src.evaluation.metrics import (
    _dcg,
    compute_all_metrics,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)

# ---------------------------------------------------------------- precision


def test_precision_full_list():
    # top 5 = [1, 2, 3, 4, 5]; relevant hits are 1 and 3 -> 2 / 5
    assert precision_at_k([1, 2, 3, 4, 5], {1, 3}, k=5) == pytest.approx(0.4)


def test_precision_short_list_counts_missing_slots_as_misses():
    # only 2 tracks returned, both relevant; the 3 empty slots are misses -> 2 / 5
    assert precision_at_k([1, 2], {1, 2}, k=5) == pytest.approx(0.4)


# ------------------------------------------------------------------- recall


def test_recall():
    # 4 relevant tracks, 2 of them (1 and 3) in the top 5 -> 2 / 4
    assert recall_at_k([1, 2, 3, 4, 5], {1, 3, 9, 10}, k=5) == pytest.approx(0.5)


# ---------------------------------------------------------------------- DCG


def test_dcg_sums_every_rank():
    # gains [2, 1, 0, 2]:
    # 2/log2(2) + 1/log2(3) + 0/log2(4) + 2/log2(5)
    # = 2 + 0.6309298 + 0 + 0.8613531 = 3.4922829
    assert _dcg([2.0, 1.0, 0.0, 2.0], k=4) == pytest.approx(3.4922829)


# --------------------------------------------------------------------- NDCG


def test_ndcg_imperfect_ranking():
    # grades {1: 2, 2: 1, 3: 0}; retrieved [1, 3, 2]
    # DCG  = 2/1 + 0/log2(3) + 1/log2(4) = 2 + 0 + 0.5 = 2.5
    # IDCG = 2/1 + 1/log2(3) + 0/log2(4) = 2 + 0.6309298 = 2.6309298
    # NDCG = 2.5 / 2.6309298 = 0.9502344
    scores = {1: 2.0, 2: 1.0, 3: 0.0}
    assert ndcg_at_k([1, 3, 2], scores, k=3) == pytest.approx(0.9502344)


def test_ndcg_ideal_uses_all_judged_tracks():
    # grades {1: 2, 2: 2, 5: 1}; retrieved [5, 1]; track 2 was judged but not retrieved
    # DCG  = 1/1 + 2/log2(3) = 1 + 1.2618595 = 2.2618595
    # IDCG = best two judged grades [2, 2] = 2/1 + 2/log2(3) = 3.2618595
    # NDCG = 2.2618595 / 3.2618595 = 0.6934264
    scores = {1: 2.0, 2: 2.0, 5: 1.0}
    assert ndcg_at_k([5, 1], scores, k=2) == pytest.approx(0.6934264)


def test_ndcg_at_5_and_10_differ_when_relevant_track_is_at_rank_7():
    # the only relevant track (grade 2) sits at rank 7
    # NDCG@5  = 0 (nothing relevant in the top 5)
    # NDCG@10: DCG = 2/log2(8) = 2/3; IDCG = 2/1 = 2; NDCG = (2/3) / 2 = 1/3
    retrieved = [10, 11, 12, 13, 14, 15, 1]
    scores = {1: 2.0}
    assert ndcg_at_k(retrieved, scores, k=5) == pytest.approx(0.0)
    assert ndcg_at_k(retrieved, scores, k=10) == pytest.approx(1 / 3)


# ---------------------------------------------------------------------- MRR


def test_mrr_first_relevant_at_rank_3():
    # first relevant track is at rank 3 -> 1/3
    assert mrr([10, 20, 1], {1}) == pytest.approx(1 / 3)


# ------------------------------------------------------ compute_all_metrics

# grades for one judged query: 1, 3 and 6 are grade 2; 2 is grade 1; 4 is grade 0
GRADES = {1: 2.0, 2: 1.0, 3: 2.0, 4: 0.0, 6: 2.0}
RETRIEVED = [1, 2, 3, 4, 5]  # 5 was never judged, so its grade counts as 0


def test_compute_all_metrics_strict_relevance_from_grades():
    # rel_threshold=2 -> relevant = {1, 3, 6}
    # precision@5 = 2/5 (1 and 3) = 0.4; recall@5 = 2/3; hit_rate@5 = 1; MRR = 1/1
    m = compute_all_metrics(RETRIEVED, relevance_scores=GRADES, rel_threshold=2)
    assert m["precision_at_5"] == pytest.approx(0.4)
    assert m["recall_at_5"] == pytest.approx(2 / 3)
    assert m["hit_rate_at_5"] == pytest.approx(1.0)
    assert m["mrr"] == pytest.approx(1.0)


def test_compute_all_metrics_lenient_relevance_from_grades():
    # rel_threshold=1 -> relevant = {1, 2, 3, 6}
    # precision@5 = 3/5 (1, 2 and 3) = 0.6; recall@5 = 3/4 = 0.75
    m = compute_all_metrics(RETRIEVED, relevance_scores=GRADES, rel_threshold=1)
    assert m["precision_at_5"] == pytest.approx(0.6)
    assert m["recall_at_5"] == pytest.approx(0.75)


# ------------------------------------------------------- cross-check: ranx


def test_agrees_with_ranx():
    """Independent check: our NDCG and precision match ranx on the same data.

    ranx's "ndcg" uses linear gain and log2 discount, takes the ideal ranking
    from the qrels (all judged tracks), and divides precision by k; "-l2" means
    only grade >= 2 counts as relevant, i.e. strict relevance.
    """
    ranx = pytest.importorskip("ranx")

    retrieved = [5, 1, 7, 3, 2, 8, 9, 4, 10, 11]  # 7, 8, 9, 10, 11 are unjudged
    grades = {1: 2, 2: 1, 3: 2, 4: 0, 5: 1, 6: 2}

    qrels = ranx.Qrels({"q": {str(t): g for t, g in grades.items()}})
    run = ranx.Run({"q": {str(t): float(len(retrieved) - i) for i, t in enumerate(retrieved)}})
    theirs = ranx.evaluate(qrels, run, ["ndcg@5", "ndcg@10", "precision@5-l2", "precision@10-l2"])

    ours = compute_all_metrics(
        retrieved, relevance_scores={t: float(g) for t, g in grades.items()}, rel_threshold=2
    )
    assert ours["ndcg_at_5"] == pytest.approx(theirs["ndcg@5"])
    assert ours["ndcg_at_10"] == pytest.approx(theirs["ndcg@10"])
    assert ours["precision_at_5"] == pytest.approx(theirs["precision@5-l2"])
    assert ours["precision_at_10"] == pytest.approx(theirs["precision@10-l2"])
