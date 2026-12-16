"""IPA input in the ph66 set: mapped like espeak-ng's phones, without espeak-ng."""
import pytest

pytest.importorskip("phonemizer")

from bournemouth_aligner.phonemizers.ph66 import make_ph66_phonemizer, ph66_phonemize_ipa  # noqa: E402


@pytest.fixture(scope="module")
def p():
    try:
        return make_ph66_phonemizer("en-us", verbose=0)
    except Exception as e:  # espeak-ng missing
        pytest.skip(f"espeak-ng not available: {e}")


def test_same_labels_as_espeak(p):
    d = ph66_phonemize_ipa(p, "ˈmaɪ ˈhaʊs")
    assert d["mipa"] == p.phonemize_sentence("my house")["mipa"]
    assert d["words"] == ["ˈmaɪ", "ˈhaʊs"] and d["word_num"] == [0, 0, 1, 1, 1]
    assert len({len(d[k]) for k in ("ph66", "pg16", "eipa", "mipa", "word_num")}) == 1


def test_ties_length_and_hiatus(p):
    assert ph66_phonemize_ipa(p, "a͡ɪ t͡ʃaː")["mipa"] == ["aɪ", "tʃ", "a:"]
    assert ph66_phonemize_ipa(p, "pa.is")["mipa"] == ["p", "a", "i", "s"]   # not aɪ


def test_pauses_and_unknown_phones(p):
    d = ph66_phonemize_ipa(p, "ka ǀ | ta")
    assert d["mipa"] == ["k", "a", "SIL", "t", "a"]
    assert d["words"] == ["ka", "<sil>", "ta"]
    assert d["unmapped"] == ["ǀ"]
    # a word that loses every phone does not leave two pauses, or one at an edge
    d = ph66_phonemize_ipa(p, "ka | ǀ | ta ‖ ǀ")
    assert d["mipa"] == ["k", "a", "SIL", "t", "a"]
    assert d["word_num"] == [0, 0, 1, 2, 2] and d["words"] == ["ka", "<sil>", "ta"]
