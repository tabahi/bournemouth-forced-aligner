"""The ph66 phonemizer's word splitting: contractions stay one word."""
import pytest

pytest.importorskip("phonemizer")

from bournemouth_aligner.ipamappers.ph66_phonemeizer import Phonemizer  # noqa: E402


def _words(text):
    # break_words_alpha needs no espeak backend, so no instance is built
    return Phonemizer.break_words_alpha(None, text)


def test_contractions_stay_whole():
    assert _words("I don't know, it's what you're doing.") == [
        "I", "don't", "know", "<SIL>", "it's", "what", "you're", "doing", "<SIL>"]


def test_typographic_apostrophe_and_elision():
    assert _words("didn’t l'homme") == ["didn’t", "l'homme"]


def test_quote_marks_are_not_words():
    assert _words("'rock' and roll") == ["rock", "and", "roll"]


def test_contraction_phonemes():
    try:
        p = Phonemizer(language="en-us")
    except Exception as e:  # espeak-ng missing
        pytest.skip(f"espeak-ng not available: {e}")
    out = p.phonemize_sentence("don't it's")
    # d oʊ n t | ɪ t s: no letter names (t iː, ɛ s) from a split at the apostrophe
    assert out["mipa"] == ["d", "oʊ", "n", "t", "ɪ", "t", "s"]
