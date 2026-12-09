"""
After decoding: what the VAD changes in a segment's `phoneme_ts`, once the path is fixed and the
gaps are filled (`nonspeech.fill_nonspeech`). Neither function moves an onset.

    extend_phone_ends   a text phone that ends at a pause grows over the speech the VAD hears
                        right after it (a trailing edge or a soft phone left under SIL), when
                        that speech stops inside the pause
    label_breaths       stretches of a pause the VAD calls breath become `breath` entries

A text phone is an entry of the transcript (`target_seq_idx` >= 0) other than SIL / noise;
everything else in a gap between two text phones is non-speech and is shrunk or split to fit.
`track` is `(start_ms, logprobs)`: the VAD's [n, 4] log probabilities for the segment, frame k
covering [start_ms + k * ms_per_frame, ... + ms_per_frame).
"""
import math

import numpy as np

from . import HUMAN, SPEECH

NONSPEECH_LABELS = ("SIL", "noise", "breath")
GUARD_MS = 50.0       # the speech run must be followed by non-speech within this, inside the gap
BRIDGE_FRAMES = 2     # breath runs separated by at most this many frames are one run


def _is_text(e):
    return int(e.get("target_seq_idx", -1)) >= 0 and e.get("phoneme_label") not in NONSPEECH_LABELS


def _log_odds(lp):
    """log P(not speech) - log P(speech) per frame."""
    rest = np.delete(lp, SPEECH, axis=1)
    m = rest.max(1, keepdims=True)
    return (m[:, 0] + np.log(np.exp(rest - m).sum(1))) - lp[:, SPEECH]


def _gaps(entries, seg_start_ms, seg_end_ms):
    """(index of the text phone before or None, index after or None, start ms, end ms)."""
    text = [i for i, e in enumerate(entries) if _is_text(e)]
    out = []
    for a, b in zip([None] + text, text + [None]):
        lo = entries[a]["end_ms"] if a is not None else seg_start_ms
        hi = entries[b]["start_ms"] if b is not None else seg_end_ms
        out.append((a, b, lo, hi))
    return out


def pause_test(track, ms_per_frame=5.0):
    """
    `(start_ms, end_ms) -> bool`: whether the VAD calls most of that stretch non-speech (log
    odds above 0 on more than half its frames). For `nonspeech.fill_nonspeech`, which otherwise
    closes a gap too short to be a pause.
    """
    start_ms, lp = track
    L = _log_odds(np.asarray(lp, dtype=np.float64))
    n = len(L)

    def is_pause(a_ms, b_ms):
        f0 = max(0, int(round((a_ms - start_ms) / ms_per_frame)))
        f1 = min(n, int(round((b_ms - start_ms) / ms_per_frame)))
        return f1 > f0 and float((L[f0:f1] > 0).mean()) > 0.5
    return is_pause


def extend_phone_ends(phoneme_ts, track, max_ms=500.0, threshold=2.0, ms_per_frame=5.0):
    """
    `phoneme_ts` with each text phone's end moved forward over the frames right after it that
    the VAD calls speech (log odds of speech above `threshold`), at most `max_ms`, but only when
    that run stops before `max_ms` and a frame the VAD calls non-speech follows within
    `GUARD_MS`, inside the same pause, or the run reaches the end of the segment (the last
    phone of a segment cut tight). A pause between two phones that the VAD hears as speech all
    the way (babble, music, reverberation) is left alone. Non-speech entries after the phone
    shrink to match.
    """
    start_ms, lp = track
    entries = sorted((dict(e) for e in phoneme_ts), key=lambda e: (e["start_ms"], e["end_ms"]))
    if not entries or len(lp) == 0 or max_ms <= 0:
        return entries
    L = _log_odds(np.asarray(lp, dtype=np.float64))
    n = len(L)
    cap = int(round(max_ms / ms_per_frame))
    guard = int(round(GUARD_MS / ms_per_frame))
    end_ms = start_ms + n * ms_per_frame
    for a, b, lo, hi in _gaps(entries, start_ms, end_ms):
        if a is None or hi - lo < ms_per_frame:
            continue
        f = int(round((lo - start_ms) / ms_per_frame))
        k = 0
        while k < cap and 0 <= f < n and L[f] < -threshold:
            f += 1
            k += 1
        if k == 0 or k >= cap:
            continue

        def inside(g):
            return 0 <= g < n and start_ms + g * ms_per_frame < hi
        # The segment's own end is a stop too: past it there is nothing to hear.
        at_seg_end = b is None and start_ms + f * ms_per_frame >= hi - 1e-6
        if not at_seg_end and not any(inside(f + j) and L[f + j] > 0 for j in range(guard)):
            continue
        new_end = min(lo + k * ms_per_frame, hi)
        entries[a]["end_ms"] = float(new_end)
        stop = b if b is not None else len(entries)
        for i in range(a + 1, stop):
            if not _is_text(entries[i]):
                entries[i]["start_ms"] = float(max(entries[i]["start_ms"], new_end))
    return [e for e in entries if _is_text(e) or e["end_ms"] - e["start_ms"] > 1e-6]


def label_breaths(phoneme_ts, track, breath_id, prob=0.7, min_ms=200.0, ms_per_frame=5.0,
                  layers=()):
    """
    `phoneme_ts` with every stretch of a pause where the VAD's top class is `human` with
    probability >= `prob`, at least `min_ms` long, as a `breath` entry (id `breath_id`,
    `inserted`, `auto: 'breath'`, confidence its mean P(human)). The SIL / noise entries there
    are cut around it. Text phones are not touched.
    """
    start_ms, lp = track
    entries = sorted((dict(e) for e in phoneme_ts), key=lambda e: (e["start_ms"], e["end_ms"]))
    lp = np.asarray(lp, dtype=np.float64)
    n = len(lp)
    if not entries or n == 0:
        return entries
    floor = math.log(prob) if prob > 0 else -math.inf
    hum = (lp.argmax(1) == HUMAN) & (lp[:, HUMAN] >= floor)
    min_frames = min_ms / ms_per_frame
    runs = []
    for _a, _b, lo, hi in _gaps(entries, start_ms, start_ms + n * ms_per_frame):
        if hi - lo < min_ms:
            continue
        f = int(math.ceil((lo - start_ms) / ms_per_frame - 1e-9))
        f1 = min(n, int((hi - start_ms) / ms_per_frame + 1e-9))
        while f < f1:
            if not hum[f]:
                f += 1
                continue
            first = last = f
            while f < f1 and (hum[f] or f - last <= BRIDGE_FRAMES):
                if hum[f]:
                    last = f
                f += 1
            if last + 1 - first >= min_frames:
                runs.append((first, last + 1))
    if not runs:
        return entries
    spans = [(start_ms + a * ms_per_frame, start_ms + b * ms_per_frame) for a, b in runs]
    out = []
    for e in entries:
        if _is_text(e):
            out.append(e)
            continue
        pieces = [(e["start_ms"], e["end_ms"])]
        for s0, e0 in spans:
            nxt = []
            for p0, p1 in pieces:
                if e0 <= p0 or s0 >= p1:
                    nxt.append((p0, p1))
                    continue
                if s0 > p0:
                    nxt.append((p0, s0))
                if e0 < p1:
                    nxt.append((e0, p1))
            pieces = nxt
        out += [dict(e, start_ms=float(p0), end_ms=float(p1)) for p0, p1 in pieces if p1 - p0 > 1e-6]
    for (a, b), (s0, e0) in zip(runs, spans):
        entry = {"phoneme_id": int(breath_id), "phoneme_label": "breath", "ipa_label": "breath",
                 "start_ms": float(s0), "end_ms": float(e0),
                 "confidence": float(np.exp(lp[a:b, HUMAN]).mean()),
                 "target_seq_idx": -1, "index": -1, "inserted": True, "auto": "breath"}
        for layer in layers:
            entry[layer] = 0
        out.append(entry)
    return sorted(out, key=lambda e: (e["start_ms"], e["end_ms"]))
