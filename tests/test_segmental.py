"""Unit tests for the segmental decoder that need no model or audio."""

import pytest
import torch

from bournemouth_aligner.segmental.aligner import path_to_onsets, viterbi_align


def reference_onsets(phone_idx, input_lens, n_positions):
    """The direct definition, B x T x S: how many of the clip's frames are on a position < i."""
    frame_ok = torch.arange(phone_idx.shape[1])[None, :] < input_lens[:, None]
    cols = torch.arange(n_positions + 1)[None, None, :]
    return ((phone_idx[:, :, None] < cols) & frame_ok[:, :, None]).sum(dim=1)


def test_skipped_positions_and_padding():
    # Clip 0 skips position 1; clip 1 is 3 frames long and the rest is padding.
    path = torch.tensor([[0, 0, 2, 2, 2, 3], [0, 1, 1, 1, 1, 1]])
    onsets = path_to_onsets(path, torch.tensor([6, 3]), 4)
    assert onsets.tolist() == [[0, 2, 2, 5, 6], [0, 1, 3, 3, 3]]
    assert onsets.dtype == torch.long


@pytest.mark.parametrize("seed", range(50))
def test_random_paths_match_the_definition(seed):
    g = torch.Generator().manual_seed(seed)
    b, t, n = (int(torch.randint(1, high, (1,), generator=g)) for high in (6, 200, 60))
    path = torch.randint(0, n, (b, t), generator=g).sort(dim=1).values
    lens = torch.randint(0, t + 1, (b,), generator=g)
    # Padding can hold anything, so make it positions that would be counted if it were read.
    path[torch.arange(t)[None, :] >= lens[:, None]] = 0
    assert torch.equal(path_to_onsets(path, lens, n), reference_onsets(path, lens, n))


def test_out_of_range_positions_match_the_definition():
    # Not valid paths: an infeasible clip's path is only discarded after this has run on it,
    # so it must not be able to raise and fail the rest of the batch.
    g = torch.Generator().manual_seed(0)
    path = torch.randint(-5, 15, (4, 100), generator=g)
    lens = torch.tensor([100, 50, 1, 0])
    assert torch.equal(path_to_onsets(path, lens, 8), reference_onsets(path, lens, 8))


def test_viterbi_path_with_an_infeasible_clip_and_padding():
    g = torch.Generator().manual_seed(0)
    log_probs = torch.randn(2, 80, 8, generator=g).log_softmax(-1)
    targets = torch.randint(1, 8, (2, 10), generator=g)
    lens = torch.tensor([60, 5])                     # 10 phones cannot fit in 5 frames
    path, feasible = viterbi_align(log_probs, targets, torch.tensor([10, 10]), lens,
                                   min_frames=3)
    assert feasible.tolist() == [True, False]
    assert path.shape == (2, 80)                     # widened back to the padded width
    assert torch.equal(path_to_onsets(path, lens, 10), reference_onsets(path, lens, 10))


# ------------------------------------------------------------------ long clips (longform.py)

from bournemouth_aligner.segmental.aligner import align_batch  # noqa: E402

# frame_rate 20 scales longform's constants (60 s first window, 0.5 s shortest break, ...) to
# frames a unit test can afford: the first window is 1200 frames.
RATE = 20.0


def synthetic_clip(seed, n_words=150, trailing=0):
    """Clean posteriors for random words of 2-4 phones (classes 1-9, 8-12 frames each), with a
    pause (SIL, class 0) after about a third of the words. Returns (log_probs [1, T, 10],
    seq [1, S], seq_lens, spectral_lens, sil_after [1, S], frame of the last phone's end)."""
    g = torch.Generator().manual_seed(seed)
    frames, seq, after = [], [], []
    for w in range(n_words):
        n = int(torch.randint(2, 5, (1,), generator=g))
        for k in range(n):
            c = int(torch.randint(1, 10, (1,), generator=g))
            frames += [c] * int(torch.randint(8, 13, (1,), generator=g))
            seq.append(c)
            after.append(k == n - 1 and w < n_words - 1)
        if float(torch.rand(1, generator=g)) < 0.35:
            frames += [0] * int(torch.randint(15, 40, (1,), generator=g))
    speech_end = max(i for i, c in enumerate(frames) if c) + 1
    frames += [0] * trailing
    t = len(frames)
    probs = torch.full((1, t, 10), 0.1 / 9)
    probs[0, torch.arange(t), torch.tensor(frames)] = 0.9
    return (probs.log(), torch.tensor([seq]), torch.tensor([len(seq)]), torch.tensor([t]),
            torch.tensor([after]), speech_end)


def _phones(entry):
    return [(p, round(o, 3)) for p, o, u in zip(entry['phones'], entry['onsets'], entry['used'])
            if u]


@pytest.mark.parametrize("seed", range(3))
def test_long_clip_in_windows_matches_one_pass(seed):
    lp, seq, lens, spec, after, _ = synthetic_clip(seed)
    one = align_batch(lp, seq, lens, spec, sil_after=after)[0]
    win = align_batch(lp, seq, lens, spec, sil_after=after, window=2400, break_conf=0.5,
                      frame_rate=RATE)[0]
    assert win['breaks'] and all(b['kind'] == 'trusted' for b in win['breaks'])
    assert win['target_idx'] == one['target_idx']
    assert _phones(win) == _phones(one)


def test_short_clip_is_one_pass():
    lp, seq, lens, spec, after, _ = synthetic_clip(0, n_words=40)
    one = align_batch(lp, seq, lens, spec, sil_after=after)[0]
    win = align_batch(lp, seq, lens, spec, sil_after=after, window=int(spec[0]),
                      break_conf=0.5, frame_rate=RATE)[0]
    assert 'breaks' not in win and win == one


def test_text_ending_long_before_the_audio_stays_within_the_window():
    # 3000 frames of silence after the text: more than the window, so the text is decoded in a
    # window-wide stretch and the rest is trailing silence, not one window over the limit.
    lp, seq, lens, spec, after, speech_end = synthetic_clip(1, n_words=60, trailing=3000)
    win = align_batch(lp, seq, lens, spec, sil_after=after, window=2400, break_conf=0.5,
                      frame_rate=RATE)[0]
    assert win['breaks'][-1]['kind'] == 'text_end'
    real = [i for i, (t, u) in enumerate(zip(win['target_idx'], win['used'])) if t >= 0 and u]
    last = real[-1]
    nxt = min(o for o, u in zip(win['onsets'][last + 1:], win['used'][last + 1:]) if u)
    assert abs(nxt - speech_end) <= 2               # the last phone ends where the speech does


def test_a_batch_decodes_each_clip_as_it_would_alone():
    """Clips that end at different frames, longer than one block of gathered emissions."""
    from bournemouth_aligner.segmental import aligner as sa
    gen = torch.Generator().manual_seed(0)
    lens = torch.tensor([sa.EMISSION_BLOCK + 60, 90, sa.EMISSION_BLOCK, sa.EMISSION_BLOCK + 1])
    lp = torch.randn(4, int(lens.max()), 9, generator=gen).log_softmax(-1)
    targets = torch.randint(1, 9, (4, 8), generator=gen)
    x = sa.expand_targets(targets, torch.full((4,), 8), sil_after=(torch.arange(8) % 3 == 2).expand(4, 8))

    def decode(rows):
        return sa.viterbi_align(
            lp[rows], x["ext"][rows], x["ext_lens"][rows], lens[rows], min_frames=6,
            soft_frames=10, opt_head=x["opt_head"][rows], opt_tail=x["opt_tail"][rows],
            inserted=x["inserted"][rows], return_score=True, class_prior_norm=False,
            entry_frames=torch.where(x["word_sil"], 4, 1)[rows])

    path, ok, score = decode(torch.arange(4))
    assert ok.all()
    for i, n in enumerate(lens.tolist()):
        alone, _, alone_score = decode(torch.tensor([i]))
        assert torch.equal(path[i, :n], alone[0, :n])
        assert score[i] == pytest.approx(float(alone_score[0]), abs=1e-2)   # float32 sums
