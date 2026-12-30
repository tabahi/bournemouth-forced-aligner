"""
Word edges of WildPhonemes v1.0.0 (https://doi.org/10.5281/zenodo.24484757), with intervals.

    python evaluation/process_alignments.py --only "cv_*_v23"     # align (evaluate.yaml)
    python evaluation/wildphonemes.py [--out local/results/wildphonemes]

The reference is read from the released label JSONs, not from the harness's SRTs.

## What is scored

WORD edges only. The set's phone boundaries inside words were placed with BFA's model, so scoring
them would reward agreeing with our own older models. The headline is the share of word STARTS
within 25 ms; ends, 10 and 50 ms are beside it.

Edges are paired through the text (`score_word_boundaries.pair_edges`), because aligners split
unspaced scripts into other words than the reference does. Two shares are given:

    acc     of ALL reference edges: one without a counterpart, or in a clip that was not
            aligned, is a miss
    paired  of the edges that have a counterpart; `coverage` says how many do

Where coverage is well below 100%, `acc` measures the word segmentation as much as the
boundaries. Japanese is left out of every average for that reason.

## Which clips

All of them, for every system. Some checkpoints were chosen on part of these clips: each language's
speakers are split into a tune and a holdout half, as `_halves` of the training repository's
p4mbfa/wild_probe.py does, and `TUNED_ON` lists the languages whose tune half chose a model. The
`selected_on` column marks those rows, and the holdout half is written beside all clips
(`half`), so the size of the effect can be checked.

## Intervals

95%, from resampling SPEAKERS with replacement; for a difference, both systems are resampled
together. An interval of a difference that includes 0 is not a difference.

## The reference is not neutral

Word edges started from the midpoint of the BFA 2.1 and MFA alignments, then were corrected. That
favours MFA and the 2.2 `mbfa-latin` (the model of BFA 2.1) over newer models. `moved` edges are
those more than 5 ms from the BFA 2.1 alignment: they are chosen by being where that model was
off, so they lean AGAINST it. The two subsets bracket the bias, they do not remove it.
"""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

# One thread each: the matrices are tiny, and a BLAS pool per process only spins.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np                                                              # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from evaluation.config import load_config                                       # noqa: E402
from evaluation.layout import CV_DATASETS, experiment_dir, list_experiments, manifest_path  # noqa: E402
from evaluation.score_word_boundaries import SILENCE_WORDS, _norm, pair_edges   # noqa: E402

# Languages (BFA codes) whose tune half chose each model's checkpoint.
TUNED_ON = {
    "mbfa-latin": {"en", "es", "fr"},
    "mbfa-abjad": {"ar", "ur"},
    "mbfa-urdu": {"ur"},
    "mbfa-fallback": {"ar", "es", "fr", "ja", "ko", "ru", "ta", "th", "vi", "yue", "zh"},
    "mbfa-english": {"en"},
}
TOLS = (10, 25, 50)
NO_AVERAGE = {"ja"}         # the word segmentations differ too much
MFA = "mfa-cv"
OLD_LATIN = "mbfa-latin-2.2"


def halves(rows):
    """Clip id -> 'tune' | 'holdout'. The same as `_halves` in p4mbfa/wild_probe.py."""
    speakers = defaultdict(list)
    for r in rows:
        speakers[r["speaker"]].append(r["clip_id"])
    return {c: ("tune", "holdout")[i % 2]
            for i, s in enumerate(sorted(speakers)) for c in speakers[s]}


def load_reference(root):
    """BFA language code -> [{clip_id, speaker, half, words, moved}]."""
    with open(os.path.join(root, "metadata.csv"), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["included"] == "1"]
    by_lang = defaultdict(list)
    for r in rows:
        by_lang[r["bfa_lang"]].append(r)
    out = {}
    for lang, rs in by_lang.items():
        half = halves(rs)
        out[lang] = []
        for r in rs:
            with open(os.path.join(root, r["label_json_path"]), encoding="utf-8") as f:
                ref = json.load(f)
            out[lang].append({
                "clip_id": r["clip_id"], "speaker": r["speaker"], "half": half[r["clip_id"]],
                "words": [(w["word"], 1000 * w["start"], 1000 * w["end"]) for w in ref["words"]],
                "moved": {kind: [w["moved"][kind] for w in ref["words"]]
                          for kind in ("start", "end")}})
    return out


def clip_edges(ref, experiment):
    """[(kind, moved, signed error in ms or nan)] for every reference edge of one clip."""
    path = os.path.join(experiment_dir(experiment), ref["clip_id"] + ".json")
    words = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            pred = json.load(f)
        # One segment from 0 s, so segment-relative and absolute times are the same.
        words = [(w["word"], w["start_ms"], w["end_ms"])
                 for seg in pred["segments"] for w in seg.get("words_ts", [])]
    # `pair_edges` skips words without a letter; the flags have to skip the same ones.
    kept = [i for i, w in enumerate(ref["words"])
            if _norm(w[0]) and w[0].strip().lower() not in SILENCE_WORDS]
    out = []
    index = {"start": 0, "end": 0}
    for kind, t, p, _ in pair_edges(ref["words"], words):
        out.append((kind, ref["moved"][kind][kept[index[kind]]], np.nan if p is None else p - t))
        index[kind] += 1
    if index != {"start": len(kept), "end": len(kept)}:
        raise ValueError(f"{ref['clip_id']}: {index} edges for {len(kept)} words")
    return out


class Scores:
    """Per-speaker counts of one system on one clip set, for one kind of edge."""

    def __init__(self, clips, edges, keep):
        self.speakers = sorted({c["speaker"] for c in clips})
        at = {s: i for i, s in enumerate(self.speakers)}
        self.n = np.zeros(len(at))
        self.paired = np.zeros(len(at))
        self.hits = {t: np.zeros(len(at)) for t in TOLS}
        errors = []
        for c in clips:
            i = at[c["speaker"]]
            e = np.array([d for kind, moved, d in edges[c["clip_id"]] if keep(kind, moved)])
            self.n[i] += len(e)
            e = e[~np.isnan(e)] if len(e) else e
            self.paired[i] += len(e)
            for t in TOLS:
                self.hits[t][i] += (np.abs(e) <= t).sum()
            errors += list(e)
        self.errors = np.array(errors)


def interval(values):
    lo, hi = np.nanpercentile(values, [2.5, 97.5])
    return round(float(lo), 1), round(float(hi), 1)


@lru_cache(maxsize=None)
def draws(n_speakers, n_boot, seed=0):
    """Resampling weights [n_boot, n_speakers]: how often each speaker is drawn."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_speakers, np.full(n_speakers, 1 / n_speakers),
                           size=n_boot).astype(float)


def share(hits, n, w=None):
    if w is None:
        return 100 * hits.sum() / max(n.sum(), 1)
    return 100 * (w @ hits) / np.maximum(w @ n, 1)


def selected_on(lang, *models):
    """Whether part of this language's clips chose the checkpoint of one of the models."""
    return "yes" if any(lang in TUNED_ON.get(m, ()) for m in models) else "no"


def row_of(lang, model, half, clips, s, n_boot, **extra):
    w = draws(len(s.speakers), n_boot)
    row = {"lang": lang, "model": model, "half": half, "selected_on": selected_on(lang, model),
           "clips": len(clips),
           "speakers": len(s.speakers), **extra, "edges": int(s.n.sum()),
           "coverage": round(share(s.paired, s.n), 1)}
    for t in TOLS:
        row[f"acc_{t}ms"] = round(share(s.hits[t], s.n), 1)
    row["acc_25ms_lo"], row["acc_25ms_hi"] = interval(share(s.hits[25], s.n, w))
    row["paired_25ms"] = round(share(s.hits[25], s.paired), 1)
    if len(s.errors):
        row["median_abs_ms"] = round(float(np.median(np.abs(s.errors))), 1)
        row["median_signed_ms"] = round(float(np.median(s.errors)), 1)
    return row


def diff_row(lang, a, b, half, sa, sb, n_boot, **extra):
    """a minus b, share of edges within 25 ms, both on the same clips."""
    w = draws(len(sa.speakers), n_boot)
    d = share(sa.hits[25], sa.n, w) - share(sb.hits[25], sb.n, w)
    lo, hi = interval(d)
    va, vb = share(sa.hits[25], sa.n), share(sb.hits[25], sb.n)
    return {"lang": lang, "a": a, "b": b, "half": half, "selected_on": selected_on(lang, a, b),
            **extra, "edges": int(sa.n.sum()),
            "a_25ms": round(va, 1), "b_25ms": round(vb, 1), "diff": round(va - vb, 1),
            "lo": lo, "hi": hi, "clear": "yes" if lo > 0 or hi < 0 else "no"}


SUBSETS = {"all": lambda moved: True, "moved": lambda moved: moved,
           "not_moved": lambda moved: not moved}


def common_edges(ea, eb):
    """Both systems' edges, with nan on every edge that either of them did not pair."""
    oa, ob = {}, {}
    for clip in ea:
        both = [(x, y) if not (np.isnan(x[2]) or np.isnan(y[2])) else None
                for x, y in zip(ea[clip], eb[clip])]
        oa[clip] = [p[0] for p in both if p]
        ob[clip] = [p[1] for p in both if p]
    return oa, ob


def find_runs(version):
    """{(lang, model): experiment} of the finished runs: BFA of `version`, and imported MFA."""
    runs = {}
    for exp in list_experiments():
        dataset, model = exp.split("__")[:2]
        if dataset not in CV_DATASETS:
            continue
        if model != MFA and not exp.endswith(f"_{version}"):
            continue
        with open(manifest_path(exp)) as f:
            manifest = json.load(f)
        if manifest.get("status") != "done":
            print(f"  {exp}: not finished, left out")
            continue
        key = (dataset[3:], model)
        if key in runs:
            raise ValueError(f"two runs for {key}: {runs[key]} and {exp}")
        runs[key] = exp
    return runs


def write(path, rows):
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"-> {path} ({len(rows)} rows)")


def score_language(lang, ref, runs, models, n_boot):
    """(score rows, difference rows) of one language."""
    scores, diffs = [], []
    edges = {m: {c["clip_id"]: clip_edges(c, runs[lang, m]) for c in ref}
             for m in models}
    picked = {h: [c for c in ref if h in ("all", c["half"])] for h in ("all", "holdout")}
    for m in models:
        missing = sum(not os.path.exists(os.path.join(experiment_dir(runs[lang, m]),
                                                      c["clip_id"] + ".json"))
                      for c in ref)
        if missing:
            print(f"  {lang} {m}: {missing} clip(s) not aligned, counted as misses")
        for half in picked:
            for kind in ("start", "end"):
                for name, sub in SUBSETS.items():
                    s = Scores(picked[half], edges[m],
                               lambda k, mv, kind=kind, sub=sub: k == kind and sub(mv))
                    scores.append(row_of(lang, m, half, picked[half], s, n_boot,
                                         kind=kind, subset=name))
    for i, x in enumerate(models):
        for y in models[i + 1:]:
            for half, clips in picked.items():
                for pairing in ("all_edges", "common_edges"):
                    ex, ey = (edges[x], edges[y]) if pairing == "all_edges" \
                        else common_edges(edges[x], edges[y])
                    for kind in ("start", "end"):
                        for name, sub in SUBSETS.items():
                            sx, sy = (Scores(clips, e, lambda k, mv, kind=kind, sub=sub:
                                             k == kind and sub(mv)) for e in (ex, ey))
                            diffs.append(diff_row(lang, x, y, half, sx, sy, n_boot, kind=kind,
                                                  subset=name, pairing=pairing))
    return scores, diffs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=os.path.join(REPO_ROOT, "local", "results", "wildphonemes"))
    ap.add_argument("--version", default="v23", help="the BFA version tag of the runs to score")
    ap.add_argument("--boot", type=int, default=10000, help="bootstrap draws")
    ap.add_argument("--jobs", type=int, default=8, help="languages scored side by side")
    a = ap.parse_args()

    root = load_config()["paths"]["audio_roots"]["cv_en"]
    ref = load_reference(root)
    runs = find_runs(a.version)
    models_of = defaultdict(list)
    for lang, model in runs:
        models_of[lang].append(model)

    langs = sorted(models_of)
    with ProcessPoolExecutor(min(a.jobs, len(langs))) as pool:
        parts = list(pool.map(score_language, langs, [ref[x] for x in langs], [runs] * len(langs),
                              [models_of[x] for x in langs], [a.boot] * len(langs)))
    scores = [row for part in parts for row in part[0]]
    diffs = [row for part in parts for row in part[1]]
    os.makedirs(a.out, exist_ok=True)
    write(os.path.join(a.out, "scores.csv"), scores)
    write(os.path.join(a.out, "differences.csv"), diffs)

    print(f"\nWord starts within 25 ms, all reference edges\n{'lang':5}{'model':24}{'chosen on':11}"
          f"{'clips':>5}{'edges':>7}{'cover':>7}{'acc':>7}  {'95% interval':15}{'paired':>7}")
    for r in scores:
        if r["kind"] == "start" and r["subset"] == r["half"] == "all":
            print(f"{r['lang']:5}{r['model']:24}{r['selected_on']:11}{r['clips']:>5}{r['edges']:>7}"
                  f"{r['coverage']:>7}{r['acc_25ms']:>7}  {r['acc_25ms_lo']:>5} - "
                  f"{r['acc_25ms_hi']:<7}{r['paired_25ms']:>7}"
                  + ("   (not in averages)" if r["lang"] in NO_AVERAGE else ""))


if __name__ == "__main__":
    main()
