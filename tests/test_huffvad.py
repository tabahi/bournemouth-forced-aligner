"""The packaged VAD (`bournemouth_aligner.huffvad`) and what BFA does with it."""
import math

import numpy as np
import pytest
import torch

from bournemouth_aligner import huffvad
from bournemouth_aligner.huffvad import post
from bournemouth_aligner.segmental.aligner import shape_emissions


def _noise(seconds, seed=0):
    g = torch.Generator().manual_seed(seed)
    return 0.05 * torch.randn(int(seconds * huffvad.SR), generator=g)


def test_checkpoint_ships_and_loads():
    m = huffvad.load_model("cpu")
    assert sum(p.numel() for p in m.parameters()) > 100_000
    assert huffvad.load_model("cpu") is m                    # loaded once


def test_frame_grid_and_calibrated_output():
    wav = _noise(1.234)
    lp = huffvad.frame_logprobs(wav)
    assert lp.shape == (huffvad.n_frames(wav.shape[0]), 4)
    assert torch.allclose(lp.exp().sum(-1), torch.ones(lp.shape[0]), atol=1e-4)


def test_gain_does_not_matter():
    wav = _noise(2.0)
    a, b = huffvad.frame_logprobs(wav), huffvad.frame_logprobs(wav * 37.0)
    assert (a - b).abs().max() < 1e-3


def test_chunking_does_not_change_the_output(monkeypatch):
    wav = _noise(40.0, seed=1)
    whole = huffvad.frame_logprobs(wav)
    monkeypatch.setattr(huffvad, "CHUNK_FRAMES", 1500)
    chunked = huffvad.frame_logprobs(wav)
    assert (whole - chunked).abs().max() < 1e-4


def test_empty_and_tiny_inputs():
    assert huffvad.frame_logprobs(torch.zeros(0)).shape == (0, 4)
    assert huffvad.frame_logprobs(torch.zeros(100)).shape == (2, 4)


# ------------------------------------------------------------------------- the Viterbi term

def _emissions(vad, **kw):
    torch.manual_seed(0)
    lp = torch.log_softmax(torch.randn(1, 6, 5), -1)
    lens = torch.tensor([6])
    base = shape_emissions(lp, lens, class_prior_norm=False, sil_class=1)
    out = shape_emissions(lp, lens, class_prior_norm=False, sil_class=1,
                          vad=None if vad is None else torch.tensor([vad]), **kw)
    return base, out


def test_vad_term_off_by_weight_or_missing():
    base, out = _emissions([5.0] * 6, vad_weight=0.0)
    assert torch.equal(base, out)
    base, out = _emissions(None, vad_weight=2.0)
    assert torch.equal(base, out)


def test_vad_term_penalises_phones_not_sil():
    vad = [-3.0, 0.0, 1.0, 3.0, 20.0, 0.5]
    base, out = _emissions(vad, vad_weight=2.0, vad_threshold=0.0)
    diff = base - out
    expect = torch.tensor([2.0 * min(max(v, 0.0), 8.0) for v in vad])
    for c in (0, 2, 3, 4):
        assert torch.allclose(diff[0, :, c], expect)
    assert torch.equal(diff[0, :, 1], torch.zeros(6))      # SIL untouched


def test_vad_term_threshold():
    base, out = _emissions([1.0, 2.0, 3.0, 0.0, 0.0, 0.0], vad_weight=1.0, vad_threshold=2.0)
    assert torch.allclose((base - out)[0, :, 0], torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0, 0.0]))


def test_vad_shorter_than_emissions_is_neutral_past_its_end():
    base, out = _emissions([4.0, 4.0], vad_weight=1.0)
    assert torch.equal(base[0, 2:], out[0, 2:])


# ------------------------------------------------------------------------- after decoding

def _lp(classes, p=0.98):
    """[n, 4] log probabilities with the given top class per frame."""
    lp = np.full((len(classes), 4), math.log((1 - p) / 3))
    for k, c in enumerate(classes):
        lp[k, c] = math.log(p)
    return lp


def _entries():
    # text phone 0-100 ms, SIL 100-300, text phone 300-400 (ms)
    return [
        {"phoneme_label": "a", "start_ms": 0.0, "end_ms": 100.0, "target_seq_idx": 0},
        {"phoneme_label": "SIL", "start_ms": 100.0, "end_ms": 300.0, "target_seq_idx": -1,
         "inserted": True},
        {"phoneme_label": "b", "start_ms": 300.0, "end_ms": 400.0, "target_seq_idx": 1},
    ]


S, Q, H = huffvad.SPEECH, huffvad.SILENCE, huffvad.HUMAN


def test_extend_over_trailing_speech():
    frames = [S] * 20 + [S] * 6 + [Q] * 34 + [S] * 20        # 30 ms of speech after 'a'
    out = post.extend_phone_ends(_entries(), (0.0, _lp(frames)), max_ms=100, threshold=2.0)
    assert out[0]["end_ms"] == 130.0
    assert out[1]["start_ms"] == 130.0 and out[1]["end_ms"] == 300.0
    assert [e["start_ms"] for e in out if e["target_seq_idx"] >= 0] == [0.0, 300.0]


def test_no_extension_when_the_pause_is_speech_all_the_way():
    frames = [S] * 80                                          # babble: never stops
    out = post.extend_phone_ends(_entries(), (0.0, _lp(frames)), max_ms=100, threshold=2.0)
    assert out[0]["end_ms"] == 100.0 and out[1]["start_ms"] == 100.0


def test_no_extension_past_the_cap():
    frames = [S] * 20 + [S] * 30 + [Q] * 10 + [S] * 20        # 150 ms of speech > 100 ms cap
    out = post.extend_phone_ends(_entries(), (0.0, _lp(frames)), max_ms=100, threshold=2.0)
    assert out[0]["end_ms"] == 100.0


def test_extension_up_to_the_segment_end():
    # the last phone of a segment cut tight: speech runs on to the segment's end
    ents = _entries()[:2]
    ents[1]["end_ms"] = 145.0
    frames = [S] * 29
    out = post.extend_phone_ends(ents, (0.0, _lp(frames)), max_ms=500, threshold=2.0)
    assert out[0]["end_ms"] == 145.0 and len(out) == 1


def test_no_extension_into_a_long_speech_tail_at_the_segment_end():
    ents = _entries()[:2]
    ents[1]["end_ms"] = 800.0
    frames = [S] * 160                                         # 700 ms > the 500 ms cap
    out = post.extend_phone_ends(ents, (0.0, _lp(frames)), max_ms=500, threshold=2.0)
    assert out[0]["end_ms"] == 100.0


def test_extension_never_crosses_the_next_phone():
    ents = _entries()
    ents[1]["end_ms"] = ents[2]["start_ms"] = 120.0
    frames = [S] * 20 + [S] * 3 + [Q] * 1 + [S] * 56
    out = post.extend_phone_ends(ents, (0.0, _lp(frames)), max_ms=100, threshold=2.0)
    assert out[0]["end_ms"] <= 120.0
    assert [e["start_ms"] for e in out if e["target_seq_idx"] >= 0] == [0.0, 120.0]


def test_breath_label_cut_out_of_the_pause():
    frames = [S] * 20 + [Q] * 4 + [H] * 30 + [Q] * 6 + [S] * 20   # breath 120-270 ms
    out = post.label_breaths(_entries(), (0.0, _lp(frames)), breath_id=2, prob=0.7,
                             min_ms=100, layers=("tone",))
    labels = [(e["phoneme_label"], e["start_ms"], e["end_ms"]) for e in out]
    assert labels == [("a", 0.0, 100.0), ("SIL", 100.0, 120.0), ("breath", 120.0, 270.0),
                      ("SIL", 270.0, 300.0), ("b", 300.0, 400.0)]
    br = out[2]
    assert br["inserted"] and br["auto"] == "breath" and br["phoneme_id"] == 2 and br["tone"] == 0
    assert 0.9 < br["confidence"] <= 1.0


def test_breath_too_short_or_unsure_is_not_labelled():
    frames = [S] * 20 + [Q] * 4 + [H] * 10 + [Q] * 26 + [S] * 20   # 50 ms
    out = post.label_breaths(_entries(), (0.0, _lp(frames)), breath_id=2, min_ms=100)
    assert "breath" not in [e["phoneme_label"] for e in out]
    frames = [S] * 20 + [Q] * 4 + [H] * 30 + [Q] * 6 + [S] * 20
    out = post.label_breaths(_entries(), (0.0, _lp(frames, p=0.5)), breath_id=2, prob=0.7,
                             min_ms=100)
    assert "breath" not in [e["phoneme_label"] for e in out]


def test_breath_never_inside_a_text_phone():
    frames = [H] * 80
    out = post.label_breaths(_entries(), (0.0, _lp(frames)), breath_id=2, min_ms=100)
    for e in out:
        if e["phoneme_label"] == "breath":
            assert e["start_ms"] >= 100.0 and e["end_ms"] <= 300.0


# ------------------------------------------------------------------------- in BFA

def test_defaults_are_set_per_family():
    from bournemouth_aligner import presets
    for fam in ("ph66", "std"):
        d = presets.decoder_defaults(fam)
        assert d["vad_noise_weight"] == 2.0 and d["vad_noise_threshold"] == 0.0
        assert d["vad_trail_ms"] == 500.0 and d["vad_trail_threshold"] == 2.0
        assert d["vad_breath"] is False


SAMPLE = "examples/samples/LJSpeech/LJ001-0002"


@pytest.fixture(scope="module")
def clip():
    import json
    return json.load(open(SAMPLE + ".srt.json"))["segments"]


_ALIGNERS = {}


def _bfa(decoder=None, **switches):
    """An aligner with these VAD switches; one per decoder setting, the switches set each time."""
    from bournemouth_aligner import BFA
    key = repr(sorted((decoder or {}).items()))
    if key not in _ALIGNERS:
        try:
            _ALIGNERS[key] = BFA(preset="en-us", device="cpu", duration_max=10, decoder=decoder)
        except Exception as e:                                  # no checkpoint / G2P here
            pytest.skip(f"Cannot initialize the aligner: {e}")
    a = _ALIGNERS[key]
    sw = {"vad": True, "noise": True, "trails": True, "breath": False}
    sw.update({k[4:] if k.startswith("vad_") else k: v for k, v in switches.items()})
    a.set_vad(**sw)
    return a


def _run(aligner, segs):
    wav = aligner.load_audio(SAMPLE + ".wav")
    return aligner.process_segments([{"segments": [dict(s) for s in segs]}], [wav])[0]


def _text(result):
    return [(p["phoneme_label"], p["start_ms"], p["end_ms"])
            for s in result["segments"] for p in s["phoneme_ts"] if not p.get("inserted")]


def test_switched_off_the_vad_is_never_run(clip, monkeypatch):
    aligner = _bfa(vad=False)

    def boom(*a, **k):
        raise AssertionError("the VAD ran although every vad_* setting is off")
    monkeypatch.setattr(huffvad, "frame_logprobs", boom)
    assert not aligner._vad_needed()
    _run(aligner, clip)


def test_extension_and_breath_never_move_an_onset(clip):
    plain = _text(_run(_bfa(vad_trails=False), clip))
    full = _run(_bfa({"vad_breath_prob": 0.0, "vad_breath_min_ms": 5.0}, vad_breath=True), clip)
    assert [(lab, s) for lab, s, _ in _text(full)] == [(lab, s) for lab, s, _ in plain]
    for s in full["segments"]:
        ents = s["phoneme_ts"]
        assert all(0.0 <= float(e["confidence"]) <= 1.0 and e["end_ms"] >= e["start_ms"]
                   for e in ents)
        assert all(a["end_ms"] <= b["start_ms"] + 1e-6 for a, b in zip(ents, ents[1:]))


def test_switches_at_init_and_later():
    from bournemouth_aligner import BFA
    a = _bfa({"vad_trail_ms": 200.0})
    assert a.vad_settings() == {"vad": True, "noise": True, "trails": True, "breath": False}
    assert a.decoder_hp["vad_trail_ms"] == 200.0 and a.decoder_hp["vad_noise_weight"] == 2.0
    a.set_vad(trails=False, breath=True)
    assert a.decoder_hp["vad_trail_ms"] == 0.0 and a.decoder_hp["vad_breath"] is True
    a.set_vad(False)
    assert a.vad_settings() == {"vad": False, "noise": False, "trails": False, "breath": False}
    assert not a._vad_needed()
    a.set_vad(True, trails=True, breath=False)
    assert a.decoder_hp["vad_trail_ms"] == 200.0                # the strength comes back
    b = BFA(preset=None, vad=False, vad_breath=True)
    assert b.vad_settings()["breath"] is False
    with pytest.raises(ValueError, match="vad_breath"):
        BFA(preset=None, decoder={"vad_breath": True})


def test_pause_test_and_fill_keep_a_short_gap_the_vad_calls_silence():
    from bournemouth_aligner import nonspeech
    is_pause = post.pause_test((0.0, _lp([S] * 20 + [Q] * 6 + [S] * 20)))
    assert is_pause(100.0, 130.0) and not is_pause(0.0, 100.0)
    phones = [{"phoneme_label": "a", "start_ms": 0.0, "end_ms": 100.0, "target_seq_idx": 0},
              {"phoneme_label": "m", "start_ms": 130.0, "end_ms": 230.0, "target_seq_idx": 1}]
    energy = np.full(230, -60.0)
    closed = nonspeech.fill_nonspeech(phones, 0.0, 230.0, energy, 1, None)
    assert [e["phoneme_label"] for e in closed] == ["a", "m"]         # 30 ms < min_gap_ms
    kept = nonspeech.fill_nonspeech(phones, 0.0, 230.0, energy, 1, None, is_pause=is_pause)
    assert [(e["phoneme_label"], e["start_ms"], e["end_ms"]) for e in kept] == \
        [("a", 0.0, 100.0), ("SIL", 100.0, 130.0), ("m", 130.0, 230.0)]
