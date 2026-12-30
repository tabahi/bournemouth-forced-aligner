"""evaluation/wildphonemes.py: the split, the pairing of edges, and the stale-cache check."""

import json

import numpy as np
import pytest

import evaluation.process_alignments as pa
import evaluation.wildphonemes as wp


def test_halves_alternate_over_sorted_speakers():
    rows = [{"speaker": s, "clip_id": c} for s, c in
            [("s2", "d"), ("s0", "a"), ("s1", "b"), ("s0", "c"), ("s3", "e")]]
    assert wp.halves(rows) == {"a": "tune", "c": "tune", "b": "holdout", "d": "tune",
                               "e": "holdout"}


def _clip(words):
    return {"clip_id": "c1", "speaker": "s", "half": "holdout", "words": words,
            "moved": {k: [False] * len(words) for k in ("start", "end")}}


def test_missing_clip_and_joined_words_are_misses(tmp_path, monkeypatch):
    monkeypatch.setattr(wp, "experiment_dir", lambda exp: str(tmp_path))
    clip = _clip([("ab", 100, 200), ("cd", 200, 300)])
    assert all(np.isnan(e[2]) for e in wp.clip_edges(clip, "x"))
    pred = {"segments": [{"words_ts": [{"word": "abcd", "start_ms": 110, "end_ms": 290}]}]}
    (tmp_path / "c1.json").write_text(json.dumps(pred))
    edges = wp.clip_edges(clip, "x")
    starts = [e[2] for e in edges if e[0] == "start"]
    assert starts[0] == 10 and np.isnan(starts[1])
    s = wp.Scores([clip], {"c1": edges}, lambda kind, moved: kind == "start")
    assert (s.n.sum(), s.paired.sum(), s.hits[25].sum()) == (2, 1, 1)


def test_rows_say_whether_the_clips_chose_a_model():
    assert wp.selected_on("en", "mbfa-latin", "mbfa-fallback") == "yes"
    assert wp.selected_on("en", "mbfa-fallback") == "no"
    assert wp.selected_on("ur", "mbfa-urdu") == "yes"


@pytest.mark.parametrize("cached, fails", [("old.ckpt", True), ("new.ckpt", False)])
def test_cached_run_of_another_checkpoint_is_refused(monkeypatch, cached, fails):
    monkeypatch.setattr(pa, "load_manifest", lambda exp: {"source_checkpoint": cached})
    monkeypatch.setattr(pa, "checkpoint_identity", lambda m: {"source_checkpoint": "new.ckpt"})
    exp = {"id": "timit__m", "method": "BFA", "model": "m"}
    if fails:
        with pytest.raises(ValueError, match="aside"):
            pa.assert_same_checkpoint(exp)
    else:
        pa.assert_same_checkpoint(exp)
