"""
How often does BFA's reading of a heteronym match what was said?

Wherever ZerZabar lists more than one reading of a word, either ZerZabar reads it from the words
around it (`by: context`), or BFA aligns each reading and keeps the one the audio fits best
(`by: audio`, `BFA._choose_readings`). This runs BFA on every TIMIT sentence with such a word, with
the decoder settings of the released TIMIT runs in `evaluate.yaml`, and compares BFA's reading,
ZerZabar's (before the audio), and the first listed reading with TIMIT's hand-labelled phones: what was said is the reading
closest to them (edit distance over the language group's tokens, a stop's closure and burst
counted once). A word whose readings are equally close is left out, and so is one whose readings
have the same tokens (they differ in stress only, which the aligner does not decode).

    python evaluation/heteronym_choice.py                       # mbfa-latin, all of TIMIT
    python evaluation/heteronym_choice.py --model mbfa-latin-benchmark --limit 50

Writes local/results/heteronyms/timit__<model>__zz<ZerZabar version>.csv, one row per heteronym.
"""

import argparse
import collections
import csv
import json
import os
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from evaluation import process_alignments as PA          # noqa: E402

OUT_DIR = os.path.join(REPO_ROOT, "local", "results", "heteronyms")


def collapse(tokens, sil_id):
    out = []
    for t in tokens:
        if t != sil_id and (not out or out[-1] != t):
            out.append(t)
    return tuple(out)


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="mbfa-latin")
    ap.add_argument("--limit", type=int, default=0, help="only the first N clips with one")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    PA.configure()
    exps = [e for e in PA.build_experiments() if e["dataset"] == "timit"
            and e["model"] == args.model and e["method"] == "BFA"]
    if not exps:
        raise SystemExit(f"no TIMIT run of {args.model} in evaluate.yaml")
    exp = dict(exps[0], device=args.device)
    print("settings of", exp["id"])
    aligner = PA.build_aligner(exp)
    aligner.warn_level = 0
    if not aligner.choose_readings:
        raise SystemExit("this BFA does not choose readings")

    clips = PA.get_paths_list("timit")
    ph = None
    rows, done, t0 = [], 0, time.time()
    for clip in clips:
        segs = json.load(open(os.path.join(REPO_ROOT, clip["srt"])))["segments"]
        if len(segs) != 1:
            continue
        text = segs[0]["text"]
        if ph is not None and not any(h["by"] != "marker" for h in
                                      ph.phonemize_sentence(text)["heteronyms"]):
            continue
        wav = aligner.load_audio(PA.resolve_audio_path("timit", clip["audio"]))
        seg = aligner.process_sentence(text, wav)["segments"][0]
        ph = aligner.phonemizer
        listed = {h["word_num"]: h for h in ph.phonemize_sentence(text)["heteronyms"]}
        chosen = [h for h in seg.get("heteronyms", ()) if h["by"] != "marker"]
        if not chosen:
            continue
        sil_id = ph.inventory.sil_id
        gold_words = [(w["w"].lower(), w["local_ph"]) for w in segs[0]["words"]]
        words = seg["words"]
        for h in chosen:
            i, word = h["word_num"], h["word"]
            nth = sum(1 for w in words[:i] if w == word)
            gold_nth = [t for w, t in gold_words if w == word.lower()]
            row = dict(clip=clip["clip_id"], word=word, text=text, readings=" ".join(h["readings"]),
                       split="test" if "/TEST/" in clip["audio"] else "train",
                       by=h["by"], first=1, g2p=listed[i]["reading"], bfa=h["reading"])
            if nth >= len(gold_nth):
                rows.append({**row, "status": "no gold word"})
                continue
            gold = collapse(gold_nth[nth], sil_id)
            layers = listed[i].get("tokens") or [ph._reading_layers(ph.g2p, ipa)
                                                 for ipa in listed[i]["readings"]]
            tokens = [collapse(t["local_ph"], sil_id) for t in layers]
            dist = [edit_distance(gold, t) for t in tokens]
            best = min(dist)
            row.update(gold=" ".join(ph.inventory.id_to_label[t] for t in gold),
                       tokens=" | ".join(" ".join(ph.inventory.id_to_label[x] for x in t)
                                         for t in tokens),
                       distance=" ".join(map(str, dist)))
            if len(set(tokens)) < 2:
                rows.append({**row, "status": "same tokens"})
                continue
            if len({tokens[k] for k in range(len(tokens)) if dist[k] == best}) > 1:
                rows.append({**row, "status": "ambiguous"})
                continue
            said = tokens[dist.index(best)]
            rows.append({**row, "status": "ok", "said": dist.index(best) + 1,
                         "first_ok": int(tokens[0] == said),
                         "g2p_ok": int(tokens[listed[i]["reading"] - 1] == said),
                         "bfa_ok": int(tokens[h["reading"] - 1] == said)})
        done += 1
        if done % 50 == 0:
            print(f"{done} clips, {len(rows)} heteronyms, {time.time() - t0:.0f} s", flush=True)
        if args.limit and done >= args.limit:
            break

    os.makedirs(OUT_DIR, exist_ok=True)
    from bournemouth_aligner import g2p
    out_path = os.path.join(OUT_DIR, f"timit__{args.model}__zz{g2p.zerzabar.__version__}.csv")
    fields = ["clip", "split", "word", "by", "status", "said", "first", "g2p", "bfa", "first_ok",
              "g2p_ok", "bfa_ok", "readings", "tokens", "gold", "distance", "text"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print("wrote", out_path)
    summarise(rows)


def summarise(rows):
    print("\nstatus:", dict(collections.Counter(r["status"] for r in rows)))
    ok = [r for r in rows if r["status"] == "ok"]
    print("                    n   first   ZerZabar  BFA")
    parts = [("train", lambda r: r["split"] == "train"), ("test", lambda r: r["split"] == "test"),
             ("by audio", lambda r: r["by"] == "audio"), ("by context", lambda r: r["by"] == "context"),
             ("by first", lambda r: r["by"] == "first"), ("all", lambda r: True)]
    for part, keep in parts:
        sel = [r for r in ok if keep(r)]
        if sel:
            n = len(sel)
            print(f"{part:12s} {n:7d}  " + "  ".join(f"{sum(r[k] for r in sel) / n:7.1%}"
                                                    for k in ("first_ok", "g2p_ok", "bfa_ok")))
    by_word = collections.defaultdict(lambda: [0, 0, 0, 0, collections.Counter()])
    for r in ok:
        s = by_word[r["word"].lower()]
        s[0] += 1
        s[1] += r["first_ok"]
        s[2] += r["g2p_ok"]
        s[3] += r["bfa_ok"]
        s[4][r["by"]] += 1
    print("\nword          n  first  ZerZabar  BFA  by")
    for word, (n, f, g, b, by) in sorted(by_word.items(), key=lambda x: -x[1][0]):
        print(f"{word:12s} {n:3d}  {f:5d}  {g:8d}  {b:4d}  {dict(by)}")


if __name__ == "__main__":
    main()
