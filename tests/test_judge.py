"""Tests for src/evaluation/judge.py failure handling.

No API calls and no database: the Claude call, the document lookup and the cache are
replaced with fakes. The rule under test: when the judge cannot produce a real grade,
it raises JudgeError instead of recording a score of 0, and nothing from the failed
batch is cached.
"""

import json

import pytest

from src.evaluation import judge


@pytest.fixture
def fake_judge(monkeypatch):
    """Patch judge.py's I/O. Returns the list that collects cached batches."""
    cached_batches = []
    monkeypatch.setattr(judge, "_fetch_cached_judgments", lambda qid, ids: {})
    monkeypatch.setattr(judge, "_fetch_track_documents", lambda ids: {t: f"doc {t}" for t in ids})
    monkeypatch.setattr(
        judge, "_cache_judgments", lambda qid, js: cached_batches.append([(j.track_id, j.score) for j in js])
    )
    return cached_batches


def _reply(*pairs):
    return json.dumps([{"track_id": t, "score": s, "reasoning": "r"} for t, s in pairs])


def test_valid_response_returns_grades_and_caches(fake_judge, monkeypatch):
    monkeypatch.setattr(judge, "_call_judge", lambda prompt: _reply((1, 2), (2, 0)))
    assert judge.judge_recommendations("C01", "q", [1, 2]) == {1: 2.0, 2: 0.0}
    assert fake_judge == [[(1, 2), (2, 0)]]


def test_api_failure_raises_and_caches_nothing(fake_judge, monkeypatch):
    def boom(prompt):
        raise RuntimeError("overloaded")

    monkeypatch.setattr(judge, "_call_judge", boom)
    with pytest.raises(judge.JudgeError, match="overloaded"):
        judge.judge_recommendations("C01", "q", [1, 2])
    assert fake_judge == []


def test_unparseable_response_raises(fake_judge, monkeypatch):
    monkeypatch.setattr(judge, "_call_judge", lambda prompt: "Sure! Here are my ratings:")
    with pytest.raises(judge.JudgeError):
        judge.judge_recommendations("C01", "q", [1, 2])
    assert fake_judge == []


def test_track_missing_from_response_raises(fake_judge, monkeypatch):
    monkeypatch.setattr(judge, "_call_judge", lambda prompt: _reply((1, 2)))
    with pytest.raises(judge.JudgeError, match="2"):
        judge.judge_recommendations("C01", "q", [1, 2])
    assert fake_judge == []


def test_out_of_range_grade_raises(fake_judge, monkeypatch):
    monkeypatch.setattr(judge, "_call_judge", lambda prompt: _reply((1, 2), (2, 3)))
    with pytest.raises(judge.JudgeError):
        judge.judge_recommendations("C01", "q", [1, 2])
    assert fake_judge == []


def test_track_without_document_raises(fake_judge, monkeypatch):
    monkeypatch.setattr(judge, "_fetch_track_documents", lambda ids: {1: "doc 1"})
    monkeypatch.setattr(judge, "_call_judge", lambda prompt: _reply((1, 2)))
    with pytest.raises(judge.JudgeError, match="2"):
        judge.judge_recommendations("C01", "q", [1, 2])


def test_successful_batches_are_cached_before_a_later_batch_fails(fake_judge, monkeypatch):
    # 12 tracks -> batches of 10 and 2; the second batch fails.
    # The first batch's grades must already be cached so a rerun doesn't pay for them again.
    replies = iter([_reply(*[(t, 1) for t in range(1, 11)])])

    def call(prompt):
        try:
            return next(replies)
        except StopIteration:
            raise RuntimeError("timeout")

    monkeypatch.setattr(judge, "_call_judge", call)
    with pytest.raises(judge.JudgeError):
        judge.judge_recommendations("C01", "q", list(range(1, 13)))
    assert fake_judge == [[(t, 1) for t in range(1, 11)]]


def test_cached_failure_placeholders_are_judged_again(monkeypatch, tmp_path):
    # An older judge.py stored score 0 with a "judge call failed" reasoning. Such a row
    # is not a judgment, so it must not count as a cache hit: track 1 is sent to the
    # judge again and its row is overwritten; track 2 (a real cached grade) is not resent.
    import contextlib
    import sqlite3

    db = tmp_path / "cache.db"
    conn = sqlite3.connect(db)
    conn.execute("""CREATE TABLE judge_cache (query_id TEXT, track_id INT, score INT, reasoning TEXT,
                    model TEXT, judged_at TIMESTAMP, PRIMARY KEY (query_id, track_id, model))""")
    conn.executemany(
        "INSERT INTO judge_cache (query_id, track_id, score, reasoning, model) VALUES (?, ?, ?, ?, ?)",
        [("C01", 1, 0, "judge call failed: timeout", judge.JUDGE_MODEL),
         ("C01", 2, 2, "fits", judge.JUDGE_MODEL)],
    )
    conn.commit()
    conn.close()

    @contextlib.contextmanager
    def fake_conn():
        c = sqlite3.connect(db)
        c.row_factory = sqlite3.Row
        yield c
        c.commit()
        c.close()

    sent = []
    monkeypatch.setattr(judge, "get_conn", fake_conn)
    monkeypatch.setattr(judge, "_fetch_track_documents", lambda ids: {t: f"doc {t}" for t in ids})
    monkeypatch.setattr(judge, "_call_judge", lambda prompt: (sent.append(prompt), _reply((1, 1)))[1])

    assert judge.judge_recommendations("C01", "q", [1, 2]) == {1: 1.0, 2: 2.0}
    assert len(sent) == 1 and "track_id 1 " in sent[0] and "track_id 2 " not in sent[0]
    with sqlite3.connect(db) as c:
        assert c.execute("SELECT score, reasoning FROM judge_cache WHERE track_id = 1").fetchone() == (1, "r")
