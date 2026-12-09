'''
Long recordings: the Viterbi in windows, cut only in a silence (2.2).

The segmental Viterbi's tables grow with frames x positions, so one pass over a long recording
with its whole text needs far more RAM than the network does (about 2.1 GB with CUPE-3-en and
3.7 GB with mbfa-latin at 300 s, growing roughly with the square of the length). A clip longer
than `window` frames is therefore decoded window by window. Shorter clips never come here and
keep their one-pass output unchanged.

Only the DP is windowed. The network, the class prior, the onset bonus and the energy and
voicing terms are computed once over the whole clip by `align_batch`, and every window reads
slices of those same emissions.

Per window (frames f0..f1, positions q0..q1 of the extended sequence):
  1. Decode with the path free to END at any word end (`viterbi_align(end_ok=...)`), given
     more text than the audio should need; if the path uses nearly all of it, give it more and
     decode again.
  2. Look for a BREAK: a silence of at least MIN_SIL_S between two words on the path, with the
     mean confidence of N_SIDE real phones on each side >= `break_conf` (the model class's
     limit), at least MIN_PROGRESS_S after the window's start and MARGIN_S before its end.
  3. Commit everything up to the LAST break. The next window starts at the cut, inside the
     same silence position, so no position is repeated or dropped.
  4. No break: grow the window (x GROW) up to `window` frames. At `window` with still none,
     cut at the longest silence passing FALLBACK_K x the limit, else at the longest silence
     between words whatever its confidence; the next window then starts `window` wide.
  5. Once the rest of the text fits in the window, finish with one-pass semantics (forced end).
     If the audio left is longer than `window`, the text is decoded in a `window`-wide stretch
     and the audio after it is trailing silence.

Decisions and measurements: paln-for-bfa22.md, step 4 (research copy:
bfa_research/scripts/windowed.py, config `win_cap`). With the window at 300 s no clip of the
YouTube quick set or of Buckeye lost more than 1 point of words against one pass.

To take this out: drop the `window` argument in `align_batch` (and `long_window_s` /
`break_conf` in presets.py and core.py); everything else is one pass again.
'''

import math
import warnings

import numpy as np
import torch

from . import aligner as sa

W0_S = 60.0             # first window
GROW = 1.5              # window growth when there is no break
MARGIN_S = 10.0         # a cut at least this far before the window's end...
MIN_PROGRESS_S = 5.0    # ...and this far after its start
MIN_SIL_S = 0.5         # shortest silence a break may be cut in
N_SIDE = 10             # real phones each side whose mean confidence a break needs
TAIL_SLACK = 40         # positions of text beyond what the window should need
FALLBACK_K = 0.5        # at the window limit: the confidence a fallback cut needs, x the limit


class _Clip:
    """One clip's inputs to the DP, whole; the windows slice them."""

    def __init__(self, log_probs, emissions, onset_bonus, ext, src, inserted, word_sil,
                 opt_head, opt_tail, sil_after, kw):
        self.kw = kw
        self.T = log_probs.shape[0]
        self.lp = log_probs[None]
        self.em = emissions[None]
        self.bonus = None if onset_bonus is None else onset_bonus[None]
        self.E = E = ext.shape[0]
        self.ext = ext[None]
        self.src = src
        self.inserted = inserted[None]
        self.opt_head, self.opt_tail = opt_head.view(1), opt_tail.view(1)
        self.entry_frames = torch.where(word_sil, int(kw['word_sil_frames']), 1)[None]
        self.entry_cost = torch.where(word_sil, float(kw['word_sil_cost']), 0.0)[None]
        sil = kw['sil_class']
        self.is_sil = (ext == sil).numpy()
        self.real = ~self.is_sil
        skippable = inserted.clone()
        if kw['sil_skippable']:
            skippable |= ext == sil
        self.skippable = skippable
        # Word of each position, from the word boundaries: the k-th source phone is in word
        # (number of boundaries before it). -1 for an inserted SIL.
        n_src = int(sil_after.shape[0])
        word_of_src = np.concatenate([[0], np.cumsum(sil_after.numpy().astype(np.int64))])[:n_src]
        srcn = src.numpy()
        self.word = np.where(srcn >= 0, word_of_src[np.clip(srcn, 0, max(0, n_src - 1))], -1)
        # The word of the last real phone at or before each position, and of the next after it.
        cur, nxt = np.full(E, -1), np.full(E, -1)
        w = -1
        for q in range(E):
            if self.real[q]:
                w = int(self.word[q])
            cur[q] = w
        w = -1
        for q in range(E - 1, -1, -1):
            nxt[q] = w
            if self.real[q]:
                w = int(self.word[q])
        self.end_ok = torch.from_numpy((cur >= 0) & (cur != nxt))[None]

    def decode(self, f0, f1, q0, q1, free_end):
        kw = self.kw
        n = f1 - f0
        sel = slice(q0, q1)
        if free_end:
            mf, sf = kw['min_frames'], kw['soft_frames']
        else:
            mf, sf = sa._feasible_min_frames(int((~self.skippable[sel]).sum()), n,
                                             kw['min_frames'], kw['soft_frames'])
        head = self.opt_head if q0 == 0 else torch.zeros(1, dtype=torch.bool)
        tail = self.opt_tail if q1 == self.E else torch.zeros(1, dtype=torch.bool)
        with sa._single_threaded():
            phone_idx, feasible = sa.viterbi_align(
                self.lp[:, f0:f1], self.ext[:, sel], torch.tensor([q1 - q0]), torch.tensor([n]),
                min_frames=mf, opt_head=head, opt_tail=tail,
                class_prior_norm=kw['class_prior_norm'], soft_frames=sf,
                soft_cost=kw['soft_cost'], sil_skippable=kw['sil_skippable'],
                sil_class=kw['sil_class'],
                onset_bonus=None if self.bonus is None else self.bonus[:, f0:f1],
                bonus_weight=kw['bonus_weight'], inserted=self.inserted[:, sel],
                entry_frames=self.entry_frames[:, sel], sil_bonus=kw['sil_bonus'],
                emissions=self.em[:, f0:f1], entry_cost=self.entry_cost[:, sel],
                end_ok=self.end_ok[:, sel] if free_end else None)
        if not free_end and not bool(feasible[0]):
            return None
        on = sa.path_to_onsets(phone_idx, torch.tensor([n]), q1 - q0)[0].numpy()
        return {'f0': f0, 'f1': f1, 'q0': q0, 'q1': q1, 'on': on,
                'end': int(phone_idx[0, n - 1])}

    def phone_conf(self, q, a, b):
        """The phone's peak posterior over its frames."""
        c = int(self.ext[0, q])
        a, b = int(a), max(int(b), int(a) + 1)
        return float(torch.exp(self.lp[0, a:min(b, self.T), c]).max()) if a < self.T else 0.0

    def candidates(self, w):
        """Silences between two words on the window's path: the global frames of the silence
        (s0, s1), its SIL positions (`runs`) and the mean confidence of N_SIDE real phones
        before and after it (-1 if fewer)."""
        q0, f0, on = w['q0'], w['f0'], w['on']
        n = w['end'] + 1
        used = [k for k in range(n) if on[k + 1] != on[k]]
        spans = {k: (f0 + on[k], f0 + on[k + 1]) for k in used}
        realk = [k for k in used if self.real[q0 + k]]
        conf = {k: self.phone_conf(q0 + k, *spans[k]) for k in realk}
        out = []
        for i in range(len(realk) - 1):
            a, b = realk[i], realk[i + 1]
            if b == a + 1 or self.word[q0 + a] == self.word[q0 + b]:
                continue
            runs, run = [], []             # unbroken runs of used SIL positions between them
            for k in range(a + 1, b):
                if k not in spans:
                    continue
                if self.is_sil[q0 + k]:
                    run.append(k)
                elif run:
                    runs.append(run)
                    run = []
            if run:
                runs.append(run)
            if not runs:
                continue
            best = max(runs, key=lambda r: spans[r[-1]][1] - spans[r[0]][0])
            before = [conf[k] for k in realk[max(0, i + 1 - N_SIDE):i + 1]]
            after = [conf[k] for k in realk[i + 1:i + 1 + N_SIDE]]
            out.append({'s0': spans[best[0]][0], 's1': spans[best[-1]][1], 'runs': best,
                        'before': float(np.mean(before)) if len(before) == N_SIDE else -1.0,
                        'after': float(np.mean(after)) if len(after) == N_SIDE else -1.0})
        return out

    def position_at(self, w, c, frame):
        """The SIL position (global) of candidate c whose span holds `frame`."""
        for k in c['runs']:
            if w['f0'] + w['on'][k] <= frame < w['f0'] + w['on'][k + 1]:
                return w['q0'] + k
        return w['q0'] + c['runs'][-1]


class _Stitch:
    """Global onsets and used flags, filled window by window."""

    def __init__(self, clip):
        self.clip = clip
        self.on = np.zeros(clip.E + 1, dtype=np.int64)
        self.used = np.zeros(clip.E, dtype=bool)
        self.filled = 0                                   # positions < filled are final

    def commit(self, w, q_end, cut=None):
        """Positions [w.q0, q_end) from window w; with `cut`, position q_end too, which holds
        the cut and keeps its start from this window (the next window starts inside it)."""
        q0, f0, on = w['q0'], w['f0'], w['on']
        for q in range(max(q0, self.filled), q_end + (1 if cut is not None else 0)):
            k = q - q0
            self.on[q] = f0 + on[k]
            self.used[q] = on[k + 1] != on[k]
        if cut is not None:
            self.used[q_end] = True
            self.filled = q_end + 1
        else:
            self.on[self.clip.E] = f0 + on[q_end - q0]
            self.filled = q_end


def _break(clip, w, limit, fps):
    """The last trusted break in the window, as (cut frame, candidate), or None."""
    best = None
    for c in clip.candidates(w):
        cut = (c['s0'] + c['s1']) // 2
        if (c['s1'] - c['s0'] >= MIN_SIL_S * fps and _in_region(w, cut, fps)
                and min(c['before'], c['after']) >= limit):
            best = (cut, c)
    return best


def _fallback(clip, w, limit, fps):
    """The longest silence between words with both sides >= `limit` (None: any confidence),
    from the window's second half if it has one there, so the cut makes progress."""
    half = w['f0'] + (w['f1'] - w['f0']) // 2
    best = {True: None, False: None}
    for c in clip.candidates(w):
        cut = (c['s0'] + c['s1']) // 2
        if _in_region(w, cut, fps) and (limit is None or min(c['before'], c['after']) >= limit):
            b = best[cut >= half]
            if b is None or (c['s1'] - c['s0']) >= (b[1]['s1'] - b[1]['s0']):
                best[cut >= half] = (cut, c)
    return best[True] or best[False]


def _in_region(w, frame, fps):
    return w['f0'] + MIN_PROGRESS_S * fps <= frame <= w['f1'] - MARGIN_S * fps


def _decode_window(clip, f0, f1, q0, rate):
    """Decode frames f0..f1 from position q0, adding text until the path does not need more.
    Returns (window, rate)."""
    while True:
        q1 = min(clip.E, q0 + int(math.ceil(rate * (f1 - f0))) + TAIL_SLACK)
        w = clip.decode(f0, f1, q0, q1, free_end=True)
        if q1 < clip.E and w['end'] >= (q1 - q0) - TAIL_SLACK // 2:
            rate *= 1.5
            continue
        return w, rate


def align_long(clip, window, break_conf, fps):
    """
    Decode one clip in windows of at most `window` frames. Returns `align_batch`'s entry for
    it (onsets as integer frames, not yet refined), plus 'breaks': one dict per cut, or None
    when the sequence cannot be fitted.
    """
    T = clip.T
    stitch = _Stitch(clip)
    f0, q0 = 0, 0
    rate = 1.5 * clip.E / T
    w0 = min(int(W0_S * fps), window)
    W = w0
    breaks = []
    while True:
        f1 = min(T, f0 + W)
        if f1 == T:                                  # last window: one-pass semantics
            w = clip.decode(f0, T, q0, clip.E, free_end=False)
            if w is None:
                return None
            stitch.commit(w, clip.E)
            break
        w, rate = _decode_window(clip, f0, f1, q0, rate)
        if w['q1'] == clip.E and w['end'] >= w['q1'] - w['q0'] - 1:
            # The rest of the text fits in this window.
            if T - f0 <= window:
                W = T - f0
                continue
            # More audio than `window` is left: decode the text in a `window`-wide stretch and
            # call the rest trailing silence, rather than open a window over the limit.
            w = clip.decode(f0, f0 + window, q0, clip.E, free_end=False)
            if w is None:
                return None
            stitch.commit(w, clip.E)
            tail = clip.E - 1
            if bool(clip.opt_tail[0]) and clip.is_sil[tail] and not stitch.used[tail]:
                stitch.on[tail] = f0 + window
                stitch.used[tail] = True
            stitch.on[clip.E] = T
            breaks.append({'cut_s': (f0 + window) / fps, 'kind': 'text_end'})
            break
        pick, kind = _break(clip, w, break_conf, fps), 'trusted'
        if pick is None and f1 - f0 >= window:
            pick, kind = _fallback(clip, w, FALLBACK_K * break_conf, fps), 'fallback'
            if pick is None:
                pick, kind = _fallback(clip, w, None, fps), 'longest'
            if pick is not None:
                # One fixed message, so Python shows it once rather than once per cut.
                warnings.warn("a long segment had no trusted pause within the window limit and "
                              "was cut in the longest pause there; the alignment next to such "
                              "a cut is less certain")
        if pick is None:
            if f1 - f0 >= window:
                warnings.warn(f"no silence between words in {(f1 - f0) / fps:.0f} s of audio "
                              f"from {f0 / fps:.1f} s: decoding a window over the "
                              f"{window / fps:.0f} s limit, which needs more memory")
            W = int(W * GROW) if f1 - f0 >= window else min(int(W * GROW), window)
            continue
        cut, c = pick
        cut = int(cut)
        qc = clip.position_at(w, c, cut)
        stitch.commit(w, qc, cut=cut)
        q0 = qc
        breaks.append({'cut_s': cut / fps, 'kind': kind,
                       'silence_s': (c['s1'] - c['s0']) / fps})
        f0, W = cut, (window if kind != 'trusted' else w0)
    return {'onsets': torch.from_numpy(stitch.on), 'used': stitch.used.tolist(),
            'breaks': breaks}
