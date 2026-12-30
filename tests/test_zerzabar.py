"""
What BFA needs from ZerZabar. Run by `tools/upgrade_zerzabar.py` before it keeps a new release.

The first part checks that the released mbfa models emit the tokens ZerZabar writes. The tables
themselves are ZerZabar's, and tested there. The second part reads
words with the real G2P models. A model that is not in the Hugging Face cache is skipped, or
downloaded with BFA_TEST_G2P=all (about 450 MB over all languages).
"""

import json
import os
import re

import pytest
import zerzabar

from bournemouth_aligner import g2p, hub, presets
from bournemouth_aligner.g2p import lang_group_inventory as LGI
from bournemouth_aligner.g2p import phoneme_features as PF
from bournemouth_aligner.phonemizers.std import PER_TOKEN, StdPhonemizer, with_reading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALL = os.environ.get("BFA_TEST_G2P") == "all"


def _read(*path):
    with open(os.path.join(ROOT, *path), encoding="utf-8") as f:
        return f.read()


# ---------------------------------------------------------------------------------------------
# the released models and ZerZabar's tables
# ---------------------------------------------------------------------------------------------

def model_labels(name):
    """`labels` of a released model's config.json: what its heads emit. From a model folder
    ($BFA_MODEL_DIR), else the cache, else (BFA_TEST_G2P=all) the Hub's current one."""
    from huggingface_hub import hf_hub_download, try_to_load_from_cache
    folder, repo = hub.find_model(name), hub.repo_id_of(name)
    if folder:
        path = os.path.join(folder, "config.json")
    elif ALL:
        path = hf_hub_download(repo, "config.json")
    else:
        path = try_to_load_from_cache(repo, "config.json")
        if not isinstance(path, str):
            pytest.skip("model not in the cache")
    with open(path, encoding="utf-8") as f:
        return json.load(f)["labels"]


@pytest.mark.parametrize("name", [n for n, s in presets.MODELS.items() if s == "std"])
def test_the_models_tokens_are_zerzabars(name):
    """BFA keeps no copy of the tables. A model must emit exactly what ZerZabar writes; if this
    fails, the model needs retraining on the new list or ZerZabar changed one by mistake."""
    labels = model_labels(name)
    assert labels["tokens"] == g2p.tokens_of(labels["lang_group"])
    assert labels["phg_names"] == list(PF.GROUP_NAMES)
    assert labels["tone_vocab"] == list(g2p.ipa.TONE_VOCAB)


def test_the_requirements_agree():
    """Both files ask for the same oldest version, and the installed one is not older."""
    oldest = {re.search(r"\bzerzabar>=([\w.]+)", _read(name)).group(1)
              for name in ("pyproject.toml", "requirements.txt")}
    assert len(oldest) == 1
    number = lambda version: [int(x) for x in re.findall(r"\d+", version)[:3]]
    assert number(zerzabar.__version__) >= number(oldest.pop())


def test_one_module_imports_zerzabar():
    found = []
    for top in ("bournemouth_aligner", "web_interface", "evaluation", "tools"):
        for folder, _, names in os.walk(os.path.join(ROOT, top)):
            for name in names:
                path = os.path.relpath(os.path.join(folder, name), ROOT)
                if name.endswith(".py") and re.search(r"^\s*(import|from) zerzabar", _read(path),
                                                      re.M):
                    found.append(path)
    assert found == [os.path.join("bournemouth_aligner", "g2p.py")]


# ---------------------------------------------------------------------------------------------
# the real models
# ---------------------------------------------------------------------------------------------

def reader(language, **options):
    """A StdPhonemizer with its model loaded, or a skip."""
    if not ALL:
        options.setdefault("verbose", 0)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
            return _load(language, options)
    return _load(language, options)


def _load(language, options):
    p = StdPhonemizer(language, **options)
    try:
        p.g2p
    except ImportError as e:
        pytest.skip(str(e))
    except Exception as e:
        if ALL:
            raise
        pytest.skip(f"G2P model not in the cache: {type(e).__name__}")
    return p


def read(p, text):
    d = p.phonemize_sentence(text)
    return {w: "".join(m for m, n in zip(d["mipa"], d["word_num"]) if n == i)
            for i, w in enumerate(d["words"])}


def test_common_english_words():
    """The words the G2P of BFA 2.2 read wrong."""
    got = read(reader("en"), "the have said upon through once laughter")
    assert got == {"the": "ðə", "have": "hæv", "said": "sɛd", "upon": "əpɑn", "through": "θɹu",
                   "once": "wəns", "laughter": "ɫæftɝ"}


def test_numbers_acronyms_and_quotes():
    d = reader("en").phonemize_sentence("The NHS paid us 1984 pounds in the US, 'don't' said ' he")
    assert d["words"] == ["The", "NHS", "paid", "us", "1984", "pounds", "in", "the", "US",
                          "<SIL>", "don't", "said", "he"]
    source = dict(zip(d["words"], d["ipa_source"]))
    assert (source["NHS"], source["US"], source["us"]) == ("spelled", "spelled", "lexicon")
    assert source["1984"] == "number" and source["<SIL>"] == ""
    assert len(d["ipa_source"]) == len(d["words"])
    assert set(d["word_num"]) == set(range(len(d["words"])))       # every word has phonemes


def test_dictionary_off_asks_the_model():
    d = reader("en", use_dictionary=False).phonemize_sentence("hello world")
    assert d["ipa_source"] == ["model", "model"]


def test_pins_win_and_stay_with_their_aligner():
    plain = reader("en")
    pinned = reader("en", pins={"Islington": "ˈɪzlɪŋtən", "said": "sɑd"})
    assert pinned.phonemize_sentence("Islington said")["ipa_source"] == ["pin", "pin"]
    assert read(pinned, "said") == {"said": "sɑd"}
    assert read(plain, "said") == {"said": "sɛd"}
    pinned.unpin("said")
    assert read(pinned, "said Islington") == {"said": "sɛd", "Islington": "ɪzlɪŋtən"}

    later = reader("en")
    later.pin("said", "sɑd")
    later.pin("said", "sid")                                        # the last pin counts
    assert read(later, "said") == {"said": "sid"}
    assert read(reader("en"), "said") == {"said": "sɛd"}
    with pytest.raises(g2p.PinError, match="said"):
        later.pin("said", "ǀa")


def test_pins_reach_a_regional_variant_and_a_language_switch(tmp_path):
    path = tmp_path / "pins.tsv"
    path.write_text("# mine\nen-us\tsaid\tsɑd\nlv\tlabdien\tlabdien\nde\tnach\tnax\n",
                    encoding="utf-8")
    p = reader("en-GB", pins=str(path))
    assert read(p, "said") == {"said": "sɑd"}
    p.set_backend("en")
    assert read(p, "said") == {"said": "sɑd"}


def test_slavic_prepositions_take_the_voicing_of_the_next_word():
    p = reader("ru")
    assert read(p, "к дому")["к"] == "ɡ"
    assert read(p, "К маме")["К"] == "k"
    assert (read(p, "С ним")["С"], read(p, "с домом")["с"]) == ("s", "z")
    assert read(p, "к, дому")["к"] == read(p, "дому к")["к"] == "k"     # not across a pause
    assert p.phonemize_sentence("к дому")["ipa_source"] == ["context", "lexicon"]
    assert reader("ru", pins={"к": "ka"}).phonemize_sentence("к дому")["eipa"][:2] == ["k", "a"]


def test_mandarin_is_segmented_on_the_models_dictionary():
    words = reader("zh")._split("狂妄的人")
    assert "".join(words) == "狂妄的人" and "狂妄" in words


def test_pashto_is_read_by_the_abjad_model():
    """BFA's own code for it: ZerZabar reads Pashto but gives it no CharsiuG2P tag."""
    p = reader("ps", pins={"کې": "ke"})
    d = p.phonemize_sentence("سلسلې په شمال کې")
    assert d["lang"] == "ps" and d["lang_group"] == "abjad" and d["n_folded"] == 0
    assert d["ipa_source"][-1] == "pin" and "model" in d["ipa_source"]


def test_rare_language_is_read_into_any_groups_tokens():
    for group in ("fallback", "latin", "abjad"):
        d = reader(g2p.RARE, lang_group=group).phonemize_sentence("labdien pasaule")
        assert d["lang"] == "rare" and d["lang_group"] == group
        assert d["local_ph"] and d["ipa_source"] == ["model", "model"]


@pytest.mark.parametrize("language",
                         [c for codes in presets.std_languages().values() for c in codes])
def test_every_language_is_read_in_its_groups_tokens(language):
    """Dictionary words of every language BFA lists: next to nothing may become <unk>."""
    if not ALL:
        pytest.skip("BFA_TEST_G2P=all runs this")
    p = reader(language)
    lexicon = p.g2p.model(p._code).lexicon
    words = sorted(lexicon.words(p._code)) if lexicon and p._code in lexicon.langs else []
    words = words[::max(1, len(words) // 500)]
    if not words:
        pytest.skip("no dictionary")
    d = p.g2p.phonemize_words(words, p._code)
    d.check()
    _, folded = g2p.to_local(d.gold_ph, p.lang_group)
    assert folded + len(d.gold_unmapped) <= 0.02 * len(d.gold_ph)


# ---------------------------------------------------------------------------
# The upgrade tool
# ---------------------------------------------------------------------------

def test_the_g2p_lists_a_heteronyms_readings_with_their_tokens():
    """BFA reads a heteronym with ZerZabar's first reading and gets every reading's tokens,
    for the aligner to choose from by the audio, where the words around it do not settle it."""
    p = reader("en")
    d = p.phonemize_sentence("we live and read")
    assert [h["word_num"] for h in d["heteronyms"]] == [1, 3]
    h = d["heteronyms"][0]
    assert (h["word"], h["reading"], h["by"]) == ("live", 1, "first")
    assert len(h["tokens"]) == len(h["readings"]) >= 2

    def word(d, i):
        return "".join(m for m, n in zip(d["mipa"], d["word_num"]) if n == i)
    # the first reading's tokens, from its IPA, are the ones the G2P wrote for the word
    assert h["tokens"][0]["local_ph"] == [t for t, n in zip(d["local_ph"], d["word_num"]) if n == 1]
    def plain(ipa):
        return ipa.replace("ˈ", "").replace("ˌ", "")
    assert word(d, 1) == plain(h["readings"][0]) != plain(h["readings"][1])
    other = with_reading(d, h, 1)
    assert word(other, 1) == plain(h["readings"][1])
    assert [word(other, i) for i in (0, 2, 3)] == [word(d, i) for i in (0, 2, 3)]
    assert other["heteronyms"][0]["reading"] == 2 and d["heteronyms"][0]["reading"] == 1
    assert all(len(other[k]) == len(other["word_num"]) for k in PER_TOKEN)


def test_a_reading_fixed_in_the_text_is_not_a_choice():
    h, = reader("en").phonemize_sentence("to record^2 it")["heteronyms"]
    assert h["by"] == "marker" and h["reading"] == 2 and "tokens" not in h


def test_a_reading_the_g2p_takes_from_the_words_around_it_is_not_a_choice():
    pytest.importorskip("zerzabar.voicing")          # ZerZabar after 0.1.3
    p = reader("en")
    for text, reading in (("we use it", 2), ("the use of it", 1)):
        h, = p.phonemize_sentence(text)["heteronyms"]
        assert (h["by"], h["reading"]) == ("context", reading) and "tokens" not in h
    assert all("tokens" in h for h in p.phonemize_sentence("we live and read")["heteronyms"])


def test_markup_in_the_text_reaches_the_g2p_and_leaves_the_word_labels_clean():
    p = reader("en")
    d = p.phonemize_sentence("Please record^2 this, b!ook sea~ and say [[tə.ˈmɑː.toʊ]]. Now")
    assert d["words"] == ["Please", "record", "this", "<SIL>", "book", "sea", "and", "say",
                          "[[tə.ˈmɑː.toʊ]]", "<SIL>", "Now"]
    source = dict(zip(d["words"], d["ipa_source"]))
    assert (source["record"], source["[[tə.ˈmɑː.toʊ]]"]) == ("marker", "inline")
    got = read(p, "Please record^2 this and say [[tə.ˈmɑː.toʊ]]")
    assert got["record"] == "ɹɪkɔɹd" and got["[[tə.ˈmɑː.toʊ]]"] == "təmɑtoʊ"
    assert read(p, "record^1")["record"] == "ɹɛkɝd"
    i = d["words"].index("sea")
    assert [ln for ln, n in zip(d["length"], d["word_num"]) if n == i][-1] > 0
    p.prefetch(["record^2 [[ˈɹɛd]]"])               # markup is read when it is used, not cached
    assert read(p, "the record")["record"] == "ɹɛkɝd"
