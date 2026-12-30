# File: tests/test_std.py
"""
Tests for the std phoneme set and the p4mbfa model family.

Nothing here downloads anything. The G2P models and the released models are
replaced by what the code path under test actually needs:

  - a p4mbfa model with RANDOM weights, written to a temp directory in the released layout
    (config.json + model.safetensors) or to a file as a training checkpoint, so loading, the
    inventory check and the whole alignment pipeline run for real;
  - segments that are already phonemized to gold indices (`gold_ph`), which is the one input
    the std set aligns without calling the G2P.

Alignments from random weights are meaningless as alignments, and the tests do not look at
where a boundary lands - only at structure: every target placed once, in order, inside the
audio, labelled in the right inventory.

    python -m pytest tests/test_std.py
"""

import json
import os
import re
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from bournemouth_aligner import BFA, hub, presets
from bournemouth_aligner.extractors import load_extractor
from bournemouth_aligner.p4mbfa import MbfaCNN
from bournemouth_aligner.phonemizers.std import StdPhonemizer, std_inventory
from bournemouth_aligner.segmental import checkpoint_family
from bournemouth_aligner.g2p import lang_codes as lc
from bournemouth_aligner.g2p import lang_group_inventory as LGI
from bournemouth_aligner.g2p import phoneme_inventory_gold as PI
from bournemouth_aligner import g2p as G

# What a p4mbfa run's yaml puts in `hyper_parameters`, as far as the decoder reads it.
DECODER_HP = dict(min_phone_frames=6, soft_phone_frames=10, soft_frame_cost=1.0,
                  sil_skippable=True, optional_sil=True, class_prior_norm=True,
                  boundary_bonus_weight=30.0, boundary_contrast_frames=17,
                  boundary_flux_source='mel', sample_rate=16000, window_size_ms=120,
                  window_stride_ms=80)


GEOMETRY_KEYS = ('sample_rate', 'window_size_ms', 'window_stride_ms')


def _random_model(lang_group):
    torch.manual_seed(0)
    return MbfaCNN(input_wav_length=1920, n_phg=15, lang_group=lang_group,
                   n_tokens=len(G.tokens_of(lang_group)), n_tones=22)


def make_checkpoint(path, lang_group='latin'):
    """A random-weight p4mbfa TRAINING checkpoint: weights and hyperparameters, no labels."""
    model = _random_model(lang_group)
    torch.save({
        'model_config': model.save_config_state_dict(),
        'hyper_parameters': dict(DECODER_HP, lang_group=lang_group,
                                 n_tokens=len(G.tokens_of(lang_group))),
        'state_dict': {f'model.{k}': v for k, v in model.state_dict().items()},
    }, path)
    return path


def make_release(directory, lang_group='latin', tokens=None, **config_overrides):
    """
    A random-weight p4mbfa model in the RELEASED layout the Hub repositories hold
    (`p4mbfa/export_hf.py` in the models repository): config.json + model.safetensors.
    """
    from safetensors.torch import save_file
    model = _random_model(lang_group)
    os.makedirs(directory, exist_ok=True)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()},
              os.path.join(directory, 'model.safetensors'), metadata={'format': 'pt'})
    config = {
        'format': 'p4mbfa', 'format_version': 1,
        'model_config': model.save_config_state_dict(),
        'geometry': {k: DECODER_HP[k] for k in GEOMETRY_KEYS},
        'decoder': {k: v for k, v in DECODER_HP.items() if k not in GEOMETRY_KEYS},
        'labels': {'lang_group': lang_group,
                   'tokens': list(tokens if tokens is not None else G.tokens_of(lang_group)),
                   'gold_fingerprint': LGI.gold_fingerprint()},
        'training': {'experiment': 'test'},
    }
    config.update(config_overrides)
    with open(os.path.join(directory, 'config.json'), 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False)
    return directory


def gold_segment(words_ipa, start=0.0, end=2.0):
    """A `.gs.json`-style segment from `[(word, [ipa, ...]), ...]`: gold indices, no G2P."""
    phonemes, word_num = [], []
    for wi, (_word, ipa) in enumerate(words_ipa):
        phonemes += ipa
        word_num += [wi] * len(ipa)
    return {"start": start, "end": end, "text": " ".join(w for w, _ in words_ipa),
            "words": [w for w, _ in words_ipa], "phonemes": phonemes, "word_num": word_num,
            "tone": [0] * len(phonemes), "stress": [0] * len(phonemes),
            "length": [0] * len(phonemes),
            "gold_ph": [PI.TOKEN_INDEX[p] for p in phonemes],
            "gold_ph_count": [1] * len(phonemes)}


HELLO_WORLD = [("hello", ["h", "ɛ", "l", "o"]), ("world", ["w", "ɝ", "l", "d"])]


@pytest.fixture(scope="module")
def latin_ckpt(tmp_path_factory):
    return make_release(str(tmp_path_factory.mktemp("models") / "mbfa-latin-test"))


@pytest.fixture(scope="module")
def aligner(latin_ckpt):
    return BFA(ckpt_path=latin_ckpt, lang="en", device="cpu",
                                   duration_max=5)


# ---------------------------------------------------------------------------------------------
# presets: language -> canonical code -> language group -> checkpoint
# ---------------------------------------------------------------------------------------------

class TestStdPresets:

    @pytest.mark.parametrize("asked, code", [
        ("en-us", "en"), ("en", "en"), ("EN-US", "en"), ("en-gb", "en-GB"),
        ("pt-br", "pt-BR"), ("cmn", "zh"), ("zh-tw", "zh-Hant"), ("deu", "de"),
        ("fr-be", "fr"), ("en-gb-x-rp", "en-GB"), ("ps", "ps"), ("PUS", "ps"),
    ])
    def test_spellings_normalise(self, asked, code):
        assert presets.normalize_std_lang(asked)[0] == code

    def test_every_canonical_code_is_routable(self):
        """A code `normalize_std_lang` returns must be one the inventory tables know."""
        for tag in lc.TAG_TO_ISO:
            code = lc.tag_to_bcp47(tag)
            assert presets.normalize_std_lang(code) == (code, None)
            assert LGI.lang_group_of(code) == presets.std_lang_group(code)

    def test_unknown_region_falls_back_with_a_note(self):
        code, note = presets.normalize_std_lang("de-at")
        assert code == "de"
        assert note and "de-at" in note

    def test_language_decides_the_checkpoint(self):
        for lang, group in (("ang", "latin"), ("de", "latin"), ("ru", "cyrillic"),
                            ("zh", "cjk"), ("yue", "cjk"), ("ja", "japanese")):
            model_name, _code, got, _note = presets.get_std_preset(lang)
            assert got == group
            assert model_name == presets.P4MBFA_MODELS[group]

    def test_english_has_a_model_of_its_own(self):
        for lang in ("en-us", "en", "en-GB", "en-gb-scotland", "eng"):
            model_name, _code, group, _note = presets.get_std_preset(lang)
            assert (model_name, group) == ("mbfa-english", "latin"), lang

    def test_pashto_has_no_charsiu_tag_but_is_covered(self):
        assert presets.get_std_preset("pus") == ("mbfa-abjad", "ps", "abjad", None)
        code, note = presets.normalize_std_lang("ps-AF")
        assert code == "ps" and "ps-AF" in note
        assert "ps" in presets.std_languages()["abjad"]
        assert StdPhonemizer("ps").lang_group == "abjad"

    def test_uncovered_language_names_the_way_out(self):
        with pytest.raises(presets.UnsupportedLanguageError, match="ph66"):
            presets.get_std_preset("bn")          # no language group has Bengali

    def test_rare_is_any_other_language(self):
        for asked in ("rare", "unknown", "und", "RARE"):
            model, code, group, note = presets.get_std_preset(asked)
            assert (model, code, group) == ("mbfa-fallback", "rare", "fallback")
            assert "model_name" in note                # how to pick a closer model
        with pytest.raises(presets.UnsupportedLanguageError, match="rare"):
            presets.get_std_preset("lv")               # never silently

    def test_excluded_language_raises(self):
        with pytest.raises(presets.UnsupportedLanguageError, match="excluded"):
            presets.get_std_preset("km")

    def test_decoder_defaults_are_the_same_for_every_set(self):
        first = presets.decoder_defaults(presets.PHONEME_SETS[0])
        assert first["boundary_bonus_weight"] == 15.0
        assert first["boundary_contrast_frames"] == 33
        # 2.1: the pause / non-speech settings
        assert first["boundary_bonus_cap"] == 2.0 and first["word_sil"] is True
        # 2.2: long segments; only the break confidence is per family (not on one scale)
        assert first["long_window_s"] == 300.0
        assert presets.decoder_defaults("ph66")["break_conf"] == 0.558
        assert presets.decoder_defaults("std")["break_conf"] == 0.281
        drop = lambda d: {k: v for k, v in d.items() if k != "break_conf"}
        for name in presets.PHONEME_SETS:
            assert drop(presets.decoder_defaults(name)) == drop(first)

    def test_phoneme_set(self):
        assert presets.resolve_phoneme_set() == presets.DEFAULT_PHONEME_SET == "std"
        assert presets.resolve_phoneme_set("ph66") == "ph66"
        with pytest.raises(ValueError):
            presets.resolve_phoneme_set("ph67")
        with pytest.raises(TypeError):
            BFA(preset=None, mapper="ph66")


# ---------------------------------------------------------------------------------------------
# the inventory and the phonemizer (no G2P model involved)
# ---------------------------------------------------------------------------------------------

class TestStdInventory:

    def test_specials_sit_where_the_models_were_trained_with_them(self):
        for group in LGI.list_all_lang_groups:
            inv = std_inventory(group)
            assert inv.tokens[:4] == ['<blank>', 'SIL', 'noise', '<unk>']
            assert (inv.pad_id, inv.sil_id) == (0, 1)
            assert inv.n_classes == LGI.n_tokens(group)
            assert inv.n_groups == 15
            assert inv.name == f"std/{group}"

    def test_the_fallback_model_takes_the_gold_tokens_of_any_language(self):
        inv = std_inventory(G.FALLBACK_GROUP)
        assert inv.tokens == list(PI.TOKENS) and (inv.pad_id, inv.sil_id) == (0, 1)
        for lang in ("en", "ur", "rare"):
            p = StdPhonemizer(lang, lang_group=G.FALLBACK_GROUP)
            d = p.phonemize_gold(gold_segment(HELLO_WORLD))
            assert d["local_ph"] == d["gold_ph"] and d["n_folded"] == 0
            assert d["lang_group"] == G.FALLBACK_GROUP
        p.set_backend("de")                          # another language, the same model
        assert p.lang_group == G.FALLBACK_GROUP
        p.set_backend("de", "latin")                 # a latin model was loaded instead
        assert p.lang_group == "latin"

    def test_every_token_has_a_group(self):
        inv = std_inventory("latin")
        assert set(inv.phoneme_id_to_group_id) == set(range(inv.n_classes))
        assert all(0 <= g < inv.n_groups for g in inv.phoneme_id_to_group_id.values())

    def test_no_silence_at_punctuation_when_off(self):
        p = StdPhonemizer("en", punctuation_sil=False)
        assert p._split("Hello, world. Now!") == ["Hello", "world", "Now"]

    def test_punctuation_sil(self):
        p = StdPhonemizer("en")                       # on by default
        assert p._split("Hello, world. Now!") == ["Hello", None, "world", None, "Now"]
        # a mark inside a token is not a pause, and neither is an apostrophe
        assert p._split("it's 3.5 o'clock") == ["it's", "3.5", "o'clock"]
        assert p._split("'don't' ' no") == ["don't", "no"]      # quote marks are not words

    def test_the_dot_of_an_ordinal_is_not_a_pause(self):
        p = StdPhonemizer("de")
        assert p._split("am 9. Mai 1984. Dann") == ["am", "9.", "Mai", "1984", None, "Dann"]
        assert p._split("am 9.") == ["am", "9"]
        assert StdPhonemizer("en")._split("on 9. Then") == ["on", "9", None, "Then"]

    def test_punctuation_sil_arabic_script(self):
        p = StdPhonemizer("ur")
        assert p._split("آپ کیسے ہیں؟ میں ٹھیک ہوں، شکریہ۔") == \
            ["آپ", "کیسے", "ہیں", None, "میں", "ٹھیک", "ہوں", None, "شکریہ"]
        p = StdPhonemizer("ar")
        assert p._split("واحد، اثنان؛ ثلاثة") == ["واحد", None, "اثنان", None, "ثلاثة"]
        # the decimal and thousands separators sit between digits and are not pauses
        assert None not in p._split("١٫٥ و ١٬٠٠٠")

    def test_punctuation_sil_other_scripts(self):
        cases = {
            "hi": "यह एक परीक्षण है। एक दो",
            "am": "ሰላም፣ እንዴት ነህ።",
            "hy": "Բարեւ՝ ինչպես ես։",
            "el": "Τι κάνεις; Καλά",
        }
        for lang, text in cases.items():
            items = StdPhonemizer(lang)._split(text)
            assert items.count(None) == 1, (lang, items)

    def test_ethiopic_word_separator_is_not_a_pause(self):
        assert None not in StdPhonemizer("am")._split("ሰላም፡እንዴት")

    def test_explicit_sil_is_always_honoured(self):
        p = StdPhonemizer("en", punctuation_sil=False)
        assert p._split("hello <SIL> world") == ["hello", None, "world"]
        # none at the edges or doubled: the aligner pads its own optional silence there
        assert p._split("<SIL> hello <SIL> <SIL> world <SIL>") == ["hello", None, "world"]

    def test_gold_segment_needs_no_g2p(self):
        p = StdPhonemizer("en")
        d = p.phonemize_gold(gold_segment(HELLO_WORLD))
        assert p._g2p is None                       # the model was never loaded
        assert d["mipa"] == ["h", "ɛ", "l", "o", "w", "ɝ", "l", "d"]
        assert d["word_num"] == [0, 0, 0, 0, 1, 1, 1, 1]
        assert d["words"] == ["hello", "world"]
        keys = ("local_ph", "gold_ph", "gold_phg", "eipa", "mipa", "tone", "stress", "length",
                "word_num")
        assert len({len(d[k]) for k in keys}) == 1

    def test_prefetch_sends_each_new_word_once(self):
        class StubG2P:
            calls = []
            def prefetch(self, words, lang, **options):
                self.calls.append((list(words), lang, options))
        p = StdPhonemizer("en", use_dictionary=False)
        p.prefetch(["", "<SIL>"])
        assert p._g2p is None                       # no words: the model is not loaded
        p._g2p, p._code = StubG2P(), "en"
        p.prefetch(["Hello world", "world, again", "hello"])
        assert p._g2p.calls == [(["Hello", "world", "again", "hello"], "en",
                                 {"dictionary": False, "rules": True})]

    def test_a_pause_reaches_the_g2p_as_an_empty_word(self):
        import zerzabar.g2p

        class StubG2P:
            def phonemize_words(self, words, lang, **options):
                self.words = list(words)
                seq = [(c, wi) for wi, w in enumerate(words) for c in w]
                gold = [PI.map_phoneme(p) for p, _ in seq]
                return zerzabar.g2p.Result(
                    lang=lang, group="", model="", words=list(words), ipa=list(words),
                    source=["lexicon" if w else "" for w in words],
                    phonemes=[p for p, _ in seq], word_num=[wi for _, wi in seq],
                    tone=[0] * len(seq), stress=[0] * len(seq), length=[0] * len(seq),
                    gold_ph_count=[len(g) for g in gold],
                    gold_ph=[PI.TOKEN_INDEX[m] for g in gold for m in g],
                    gold_phg=[0 for g in gold for _ in g])
        p = StdPhonemizer("en")
        p._g2p, p._code = StubG2P(), "en"
        d = p.phonemize_sentence("k, do na <SIL> t")
        assert p._g2p.words == ["k", "", "do", "na", "", "t"]
        assert d["words"] == ["k", "<SIL>", "do", "na", "<SIL>", "t"]
        assert d["eipa"] == ["k", "SIL", "d", "o", "n", "a", "SIL", "t"]
        assert d["word_num"] == [0, 1, 2, 2, 3, 3, 4, 5]
        assert d["ipa_source"] == ["lexicon", "", "lexicon", "lexicon", "", "lexicon"]

    def test_pins_are_read_in_every_form(self, tmp_path):
        path = tmp_path / "pins.tsv"
        path.write_text("# lang word ipa\nde\tnach\tnax\n", encoding="utf-8")
        assert G.parse_pins(None, "en") == []
        assert G.parse_pins({"a": "b"}, "en") == [("en", "a", "b")]
        assert G.parse_pins({"fr": {"a": "b"}}, "en") == [("fr", "a", "b")]
        assert G.parse_pins([str(path), {"a": "b"}, ("ru", "c", "d")], "en") == [
            ("de", "nach", "nax"), ("en", "a", "b"), ("ru", "c", "d")]
        path.write_text("de nach nax\n", encoding="utf-8")
        with pytest.raises(G.PinError, match="pins.tsv:1"):
            StdPhonemizer("de", pins=str(path))

    def test_the_old_g2p_folder_variable_is_refused(self, monkeypatch):
        monkeypatch.setenv("BFA_G2P_DIR", "/somewhere")
        with pytest.raises(ValueError, match="ZERZABAR_MODELS"):
            StdPhonemizer("en").phonemize_sentence("hello")

    def test_gold_token_outside_the_group_folds_to_unk(self):
        # A Mandarin retroflex is in gold but not on Japanese's 28-token list.
        outside = next(t for t in LGI.tokens("cjk")[4:] if t not in LGI.tokens("japanese"))
        p = StdPhonemizer("ja")
        d = p.phonemize_gold(gold_segment([("x", [outside])]))
        assert d["mipa"] == ["<unk>"] and d["n_folded"] == 1
        assert d["eipa"] == [outside]               # what it was is still on record


# ---------------------------------------------------------------------------------------------
# checkpoints: family detection and the inventory check
# ---------------------------------------------------------------------------------------------

class TestCheckpoints:

    def test_family_is_read_off_model_config(self):
        assert checkpoint_family({'model_config': {'n_tokens': 208, 'lang_group': 'latin'}}) == 'p4mbfa'
        assert checkpoint_family({'model_config': {'phoneme_classes': 66}}) == 'p3cupe'
        with pytest.raises(ValueError):
            checkpoint_family({'model_config': {'something': 1}})

    def test_extractor_reads_everything_from_the_checkpoint(self, latin_ckpt):
        ex = load_extractor(latin_ckpt)
        assert (ex.family, ex.lang_group) == ('p4mbfa', 'latin')
        assert (ex.classes_dim, ex.groups_dim, ex.tones_dim) == (LGI.n_tokens('latin'), 15, 22)
        assert ex.ms_per_frame == 5.0
        assert ex.decoder_hp['soft_phone_frames'] == 10
        out = ex.encode_clip(torch.randn(1, 16000), return_embeddings=True, return_flux=True)
        frames = out['ph'].shape[1]
        assert out['ph'].shape == (1, frames, ex.classes_dim)
        assert out['group'].shape == (1, frames, 15)
        assert out['tone'].shape == (1, frames, 22)
        assert out['flux'].shape == (1, frames)

    def test_inventory_check_accepts_its_own_group(self, latin_ckpt):
        load_extractor(latin_ckpt).check_inventory(std_inventory('latin'))

    def test_inventory_check_rejects_another_group(self, latin_ckpt):
        with pytest.raises(ValueError, match="cjk"):
            load_extractor(latin_ckpt).check_inventory(std_inventory('cjk'))

    def test_inventory_check_rejects_a_regenerated_token_list(self, tmp_path):
        """Same group, same size, two tokens swapped: only the release's token list catches it."""
        tokens = list(LGI.tokens('latin'))
        tokens[10], tokens[11] = tokens[11], tokens[10]
        path = make_release(str(tmp_path / "stale"), tokens=tokens)
        with pytest.raises(ValueError, match="different 'latin' token list"):
            load_extractor(path).check_inventory(std_inventory('latin'))

    def test_training_checkpoint_still_loads(self, tmp_path):
        """A raw training checkpoint has no token list; the group and the count are checked."""
        path = make_checkpoint(str(tmp_path / "raw.pt"))
        ex = load_extractor(path)
        assert ex.stamp is None and ex.release is None
        ex.check_inventory(std_inventory('latin'))
        with pytest.raises(ValueError, match="cjk"):
            ex.check_inventory(std_inventory('cjk'))

    def test_release_and_training_checkpoint_are_the_same_model(self, latin_ckpt, tmp_path):
        """Both layouts of the same weights give the same posteriors."""
        a = load_extractor(latin_ckpt)
        b = load_extractor(make_checkpoint(str(tmp_path / "raw.pt")))
        assert a.decoder_hp == b.decoder_hp
        assert a.release['training']['experiment'] == 'test'
        wav = torch.randn(1, 16000)
        assert torch.equal(a.encode_clip(wav)['ph'], b.encode_clip(wav)['ph'])

    def test_release_directory_must_be_complete(self, tmp_path):
        path = make_release(str(tmp_path / "half"))
        os.remove(os.path.join(path, 'model.safetensors'))
        with pytest.raises(ValueError, match="model.safetensors"):
            load_extractor(path)

    @pytest.mark.parametrize("override, match", [
        ({'format': 'something'}, "format 'something'"),
        ({'format_version': 2}, "format version 2"),
        ({'format': 'p3cupe'}, "p4mbfa"),
    ])
    def test_release_of_another_format_is_refused(self, tmp_path, override, match):
        path = make_release(str(tmp_path / "other"), **override)
        with pytest.raises(ValueError, match=match):
            load_extractor(path)

    def test_missing_decoder_setting_is_an_error_not_a_default(self, tmp_path):
        path = make_checkpoint(str(tmp_path / "x.pt"))
        ckpt = torch.load(path, weights_only=False)
        del ckpt['hyper_parameters']['soft_phone_frames']
        torch.save(ckpt, path)
        with pytest.raises(ValueError, match="soft_phone_frames"):
            load_extractor(path)


# ---------------------------------------------------------------------------------------------
# the aligner, end to end, on a random-weight checkpoint
# ---------------------------------------------------------------------------------------------

class TestStdAligner:

    def test_checkpoint_decides_the_phoneme_set(self, aligner):
        assert aligner.phoneme_set == "std"
        assert aligner.extractor.family == "p4mbfa"
        assert aligner.inventory.name == "std/latin"
        assert (aligner.silence_class, aligner.pad_class) == (1, 0)
        assert (aligner.phonemes_key, aligner.phoneme_groups_key) == ("local_ph", "gold_phg")

    def test_low_confidence_level_is_the_familys_unless_given(self, aligner, latin_ckpt):
        assert aligner.low_confidence_level == aligner.extractor.low_confidence_level == 0.1
        a = BFA(ckpt_path=latin_ckpt, lang="en", device="cpu",
                                    low_confidence_level=0.3)
        assert a.low_confidence_level == 0.3
        from bournemouth_aligner.p3cupe import CupeExtractor
        assert 0.0 < CupeExtractor.low_confidence_level < 1.0
        assert CupeExtractor.low_confidence_level != aligner.extractor.low_confidence_level

    def test_asking_for_the_other_set_raises(self, latin_ckpt):
        with pytest.raises(ValueError, match="phoneme_set='ph66'"):
            BFA(ckpt_path=latin_ckpt, lang="en", phoneme_set="ph66",
                                    device="cpu")

    def test_language_of_another_group_raises(self, latin_ckpt):
        with pytest.raises(ValueError, match="latin"):
            BFA(ckpt_path=latin_ckpt, lang="ru", device="cpu")

    def test_rare_language_takes_the_models_group(self, latin_ckpt, tmp_path):
        abjad = make_release(str(tmp_path / "mbfa-abjad-test"), lang_group="abjad")
        a = BFA(ckpt_path=abjad, lang="rare", device="cpu")
        assert (a.lang, a.inventory.name) == ("rare", "std/abjad")
        seg = {"start": 0.0, "end": 2.0, "ipa": "ʕala"}
        out = a.process_segments([{"segments": [seg]}], [torch.randn(1, 32000)])[0]
        assert out["lang"] == "rare" and out["segments"][0]["ipa_source"] == ["ipa"]
        assert a.phonemizer._g2p is None                # IPA: no G2P
        a.load_model(ckpt_path=latin_ckpt)              # another group's model, same language
        assert (a.lang, a.inventory.name) == ("rare", "std/latin")

    def test_the_fallback_model_aligns_any_language(self, latin_ckpt, tmp_path, monkeypatch):
        monkeypatch.setenv("BFA_MODEL_DIR", str(tmp_path))
        make_release(str(tmp_path / "mbfa-fallback"), lang_group="fallback")
        a = BFA(lang="rare", device="cpu")               # its default model
        assert (a.lang, a.inventory.name) == ("rare", "std/fallback")
        seg = {"start": 0.0, "end": 2.0, "ipa": "ʕala"}
        out = a.process_segments([{"segments": [seg]}], [torch.randn(1, 32000)])[0]
        assert out["segments"][0]["ipa_source"] == ["ipa"]
        a.load_model(ckpt_path=latin_ckpt)               # and back to a group's model
        assert a.inventory.name == "std/latin"
        b = BFA(model_name="mbfa-fallback", lang="ru", device="cpu")
        assert (b.lang, b.inventory.name) == ("ru", "std/fallback")
        b.phonemizer.set_backend(language="fr")          # same model, so the same tokens
        assert b.phonemizer.inventory.name == "std/fallback"

    def test_old_language_spellings_are_accepted(self, latin_ckpt):
        a = BFA(ckpt_path=latin_ckpt, lang="pt-br", device="cpu")
        assert a.lang == "pt-BR"

    def test_gold_segment_is_aligned_without_the_g2p(self, aligner):
        wav = torch.randn(1, 32000)
        result = aligner.process_segments([{"segments": [gold_segment(HELLO_WORLD)]}], [wav],
                                          do_groups=True)[0]
        assert aligner.phonemizer._g2p is None
        assert result["phoneme_set"] == "std/latin" and result["lang"] == "en"

        seg = result["segments"][0]
        # 2.1: what the text does not cover is labelled too, as inserted SIL / noise that
        # belongs to no target and no word; together they tile the segment without overlap.
        every = seg["phoneme_ts"]
        extra = [p for p in every if p.get("inserted")]
        assert all(p["target_seq_idx"] == -1 and p["phoneme_label"] in ("SIL", "noise")
                   and isinstance(p["confidence"], float) and 0.0 <= p["confidence"] <= 1.0
                   for p in extra)
        assert all(a["end_ms"] <= b["start_ms"] + 1e-6 for a, b in zip(every, every[1:]))
        phones = [p for p in every if not p.get("inserted")]
        # forced alignment: every target placed exactly once, in order, inside the audio
        assert [p["target_seq_idx"] for p in phones] == list(range(8))
        assert [p["phoneme_label"] for p in phones] == ["h", "ɛ", "l", "o", "w", "ɝ", "l", "d"]
        assert [p["phoneme_id"] for p in phones] == seg["local_ph"]
        assert all(0.0 <= a["start_ms"] < a["end_ms"] <= 2000.0 for a in phones)
        assert all(a["end_ms"] <= b["start_ms"] + 1e-6 for a, b in zip(phones, phones[1:]))
        # the std layers ride along on every phoneme
        assert all({"tone", "stress", "length"} <= set(p) for p in phones)
        # groups are the phoneme segmentation relabelled, in the 15 gold groups
        assert [g["group_id"] for g in seg["group_ts"]] == seg["gold_phg"]
        assert {g["group_label"] for g in seg["group_ts"]} <= set(aligner.group_id_to_label.values())

        words = seg["words_ts"]
        assert [w["word"] for w in words] == ["hello", "world"]
        assert [len(w["local_ph"]) for w in words] == [4, 4]
        assert words[0]["end_ms"] <= words[1]["start_ms"] + 1e-6

    def test_batch_of_ragged_segments(self, aligner):
        """Padding is `<blank>`, which is never a target, so a short row is not lengthened."""
        short = gold_segment([("hi", ["h", "a"])], end=1.0)
        long = gold_segment(HELLO_WORLD, start=1.0, end=3.0)
        result = aligner.process_segments([{"segments": [short, long]}], [torch.randn(1, 48000)])[0]
        assert [len([p for p in s["phoneme_ts"] if not p.get("inserted")])
                for s in result["segments"]] == [2, 8]

    def test_low_level_batch_takes_local_ids(self, aligner):
        ids = [PI.TOKEN_INDEX[p] for p in ("h", "ɛ", "l", "o")]
        local = LGI.to_local(ids, "en")["local_ph"]
        wav = aligner._rms_normalize(torch.randn(16000))
        stamps, _, _ = aligner.extract_timestamps_from_segment_batch(
            wav.unsqueeze(0), [16000], [local], extract_embeddings=False, do_groups=False)
        assert [int(t[0]) for t in stamps[0]["phoneme_timestamps"]] == local

    def test_textgrid(self, aligner):
        result = aligner.process_segments([{"segments": [gold_segment(HELLO_WORLD)]}],
                                          [torch.randn(1, 32000)])[0]
        assert "TextGrid" in aligner.convert_to_textgrid(result)


# ---------------------------------------------------------------------------------------------
# IPA input and TextGrid transcripts (2.2.1)
# ---------------------------------------------------------------------------------------------

def _write_textgrid(path, tiers, xmax=2.0):
    """A long-format TextGrid from `{name: [(start, end, label), ...]}`."""
    lines = ['File type = "ooTextFile"', 'Object class = "TextGrid"', '', 'xmin = 0',
             f'xmax = {xmax}', 'tiers? <exists>', f'size = {len(tiers)}', 'item []:']
    for n, (name, intervals) in enumerate(tiers.items(), 1):
        lines += [f'    item [{n}]:', '        class = "IntervalTier"', f'        name = "{name}"',
                  '        xmin = 0', f'        xmax = {xmax}',
                  f'        intervals: size = {len(intervals)}']
        for i, (a, b, label) in enumerate(intervals, 1):
            lines += [f'        intervals [{i}]:', f'            xmin = {a}',
                      f'            xmax = {b}', f'            text = "{label}"']
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    return path


class TestIpaInput:

    def test_ipa_needs_no_g2p(self):
        p = StdPhonemizer("en")
        d = p.phonemize_ipa("həˈloʊ | wɝld")
        assert p._g2p is None
        assert d["words"] == ["həˈloʊ", "<SIL>", "wɝld"]
        assert d["mipa"][:2] == ["h", "ə"] and d["mipa"][-1] == "d" and "SIL" in d["mipa"]
        keys = ("local_ph", "gold_ph", "gold_phg", "eipa", "mipa", "tone", "stress", "length",
                "word_num")
        assert len({len(d[k]) for k in keys}) == 1

    def test_layers_are_read_off(self):
        d = StdPhonemizer("ru").phonemize_ipa("ˈmaːma")
        assert d["mipa"] == ["m", "a", "m", "a"]
        assert d["stress"] == [0, 1, 0, 0]          # on the nucleus, not the onset
        assert d["length"] == [0, 2, 0, 0]
        tone = StdPhonemizer("zh").phonemize_ipa("ma˥˩ ma˧˥")["tone"]
        assert tone[1] and tone[3] and tone[1] != tone[3]

    def test_tie_bar_keeps_an_affricate_whole(self):
        p = StdPhonemizer("ru")
        assert p.phonemize_ipa("t͡ɕa")["eipa"] == ["t͡ɕ", "a"]
        assert p.phonemize_ipa("tɕa")["eipa"] == ["t", "ɕ", "a"]

    def test_a_phoneme_of_two_tokens_is_written_once(self):
        d = StdPhonemizer("de").phonemize_ipa("bɔ͡ɪtə ba͡ɪ ɪɪ")
        assert d["mipa"] == ["b", "ɔ", "ɪ", "t", "ə", "b", "a͡ɪ", "ɪ", "ɪ"]
        assert d["eipa"] == ["b", "ɔ͡ɪ", "-", "t", "ə", "b", "a͡ɪ", "ɪ", "ɪ"]
        assert d["word_num"] == [0, 0, 0, 0, 0, 1, 1, 2, 2]

    def test_textgrid_joins_a_phoneme_of_two_tokens(self):
        from bournemouth_aligner.utils import dict_to_textgrid

        def ph(label, a, b, conf=0.5, **kw):
            return dict(ipa_label=label, start_ms=a, end_ms=b, confidence=conf, **kw)

        def labels(phones, **kw):
            tg = dict_to_textgrid({"segments": [{"end": 0.4, "phoneme_ts": phones}]}, **kw)
            return re.findall(r'xmin = (\S+)\n\s+xmax = (\S+)\n\s+text = "(.*)"', tg)

        phones = [ph("b", 0, 100), ph("ɔ͡ɪ", 100, 200, 0.2), ph("-", 200, 300, 0.4),
                  ph("ə", 300, 400)]
        assert labels(phones) == [("0.0", "0.1", "b"), ("0.1", "0.3", "ɔ͡ɪ"), ("0.3", "0.4", "ə")]
        assert labels(phones, include_confidence=True)[1][2] == "ɔ͡ɪ (0.30)"
        assert phones[1]["end_ms"] == 200                     # the caller's data is untouched
        apart = [ph("ɔ͡ɪ", 0, 100), ph("SIL", 100, 200, inserted=True), ph("-", 200, 400)]
        assert [x[2] for x in labels(apart)] == ["ɔ͡ɪ", "SIL", "-"]

    def test_pauses_and_syllable_breaks(self):
        p = StdPhonemizer("en")
        assert p.phonemize_ipa("ka.ta")["words"] == ["ka.ta"]
        assert p.phonemize_ipa("| ka ‖ ‖ ta |")["words"] == ["ka", "<SIL>", "ta"]
        assert p.phonemize_ipa("ka, ta")["words"] == ["ka", "<SIL>", "ta"]
        assert StdPhonemizer("en", punctuation_sil=False).phonemize_ipa(
            "ka, ta")["words"] == ["ka", "ta"]
        assert p.phonemize_ipa("ˈ |")["mipa"] == []

    def test_unknown_phoneme_is_reported(self):
        d = StdPhonemizer("en").phonemize_ipa("ǀa")
        assert d["gold_unmapped"] == ["ǀ"] and d["mipa"][0] == "<unk>"

    def test_ipa_segment_is_aligned_without_the_g2p(self, aligner):
        wav = torch.randn(1, 32000)
        seg = {"start": 0.0, "end": 2.0, "ipa": "hɛlo wɝld"}
        result = aligner.process_segments([{"segments": [seg]}], [wav])[0]
        assert aligner.phonemizer._g2p is None
        seg = result["segments"][0]
        phones = [p for p in seg["phoneme_ts"] if not p.get("inserted")]
        assert [p["phoneme_label"] for p in phones] == ["h", "ɛ", "l", "o", "w", "ɝ", "l", "d"]
        assert [w["word"] for w in seg["words_ts"]] == ["hɛlo", "wɝld"]

    def test_process_sentence_ipa(self, aligner):
        out = aligner.process_sentence("hɛlo", torch.randn(1, 16000), ipa=True)
        labels = [p["phoneme_label"] for p in out["segments"][0]["phoneme_ts"]
                  if not p.get("inserted")]
        assert labels == ["h", "ɛ", "l", "o"]


class TestTextGrid:

    def test_read_long_and_short_format(self, tmp_path):
        from bournemouth_aligner.utils import read_textgrid
        long_tg = _write_textgrid(tmp_path / "a.TextGrid",
                                  {"empty": [(0, 2.0, "")],
                                   "ipa [1]": [(0, 1.0, 'a ""b""'), (1.0, 2.0, "! x")]})
        tiers = read_textgrid(str(long_tg))
        assert [t["name"] for t in tiers] == ["empty", "ipa [1]"]
        assert tiers[1]["intervals"] == [(0.0, 1.0, 'a "b"'), (1.0, 2.0, "! x")]

        short = ('File type = "ooTextFile"\nObject class = "TextGrid"\n\n0\n2\n<exists>\n1\n'
                 '"TextTier"\n"pts"\n0\n2\n1\n0.5\n"ʃ"\n')
        path = tmp_path / "b.TextGrid"
        path.write_text(short, encoding="utf-16")
        assert read_textgrid(str(path)) == [
            {"name": "pts", "class": "TextTier", "intervals": [(0.5, 0.5, "ʃ")]}]

    def test_segments_from_a_tier(self, tmp_path):
        tg = str(_write_textgrid(tmp_path / "s.TextGrid",
                                 {"notes": [(0, 2.0, "")],
                                  "ipa": [(0, 0.8, "hɛlo"), (0.8, 1.0, ""),
                                          (1.0, 2.0, "wɝld")]}))
        segs, tier = BFA.textgrid_segments(tg, ipa=True)        # first tier WITH text
        assert tier["name"] == "ipa"
        assert [(s["start"], s["end"], s["ipa"]) for s in segs] == [
            (0.0, 0.8, "hɛlo"), (1.0, 2.0, "wɝld")]
        assert BFA.textgrid_segments(tg, tier="2")[1]["name"] == "ipa"
        assert "ipa" not in BFA.textgrid_segments(tg, tier="ipa")[0][0]
        with pytest.raises(ValueError, match="no interval tier named"):
            BFA.textgrid_segments(tg, tier="words")

    def test_process_textgrid_file(self, aligner, tmp_path):
        import soundfile as sf
        from bournemouth_aligner.utils import read_textgrid
        wav_path = str(tmp_path / "clip.wav")
        sf.write(wav_path, torch.randn(32000).numpy() * 0.1, 16000)
        tg = str(_write_textgrid(tmp_path / "in.TextGrid",
                                 {"ipa": [(0, 0.9, "hɛlo"), (0.9, 1.1, ""),
                                          (1.1, 2.0, "wɝld")]}))
        out_tg = str(tmp_path / "out.TextGrid")
        result = aligner.process_textgrid_file(tg, wav_path, ipa=True,
                                               textgrid_out_path=out_tg)
        assert len(result["segments"]) == 2
        tiers = {t["name"]: t["intervals"] for t in read_textgrid(out_tg)}
        assert set(tiers) == {"phonemes", "words", "ipa"}
        # every segment is in it, and every tier tiles the file
        assert [lab for _, _, lab in tiers["words"] if lab] == ["hɛlo", "wɝld"]
        for intervals in tiers.values():
            assert intervals[0][0] == 0.0 and intervals[-1][1] == pytest.approx(2.0)
            assert all(a[1] == b[0] for a, b in zip(intervals, intervals[1:]))
            assert all(a < b for a, b, _ in intervals)

    def test_writer_includes_every_segment(self):
        from bournemouth_aligner.utils import dict_to_textgrid
        data = {"segments": [
            {"end": 1.0, "phoneme_ts": [{"start_ms": 100, "end_ms": 400, "ipa_label": "a"}],
             "words_ts": [{"start_ms": 100, "end_ms": 400, "word": 'say "a"'}]},
            {"end": 2.0, "phoneme_ts": [{"start_ms": 1200, "end_ms": 1500, "ipa_label": "b"}],
             "words_ts": [{"start_ms": 1200, "end_ms": 1500, "word": "b"}]}]}
        tg = dict_to_textgrid(data)
        assert 'text = "a"' in tg and 'text = "b"' in tg
        assert 'text = "say ""a"""' in tg
        assert "xmax = 2.0" in tg


# ---------------------------------------------------------------------------------------------
# hub: where files are looked for (no network)
# ---------------------------------------------------------------------------------------------

class TestHub:

    def test_names_map_to_this_accounts_repositories(self):
        assert hub.repo_id_of("mbfa-latin") == "Tabahi/mbfa-latin"
        assert hub.repo_id_of("someone/their-model") == "someone/their-model"

    def test_every_preset_names_a_published_model(self):
        assert set(presets.P4MBFA_MODELS.values()) <= set(presets.MODELS)
        for name in (presets.P3CUPE_EN, presets.P3CUPE_EN_BASE, presets.P3CUPE_MLS7):
            assert presets.MODELS[name] == "ph66"
        assert presets.MODELS[presets.MBFA_FALLBACK] == "std"
        assert presets.ph66_model("en-gb") == presets.P3CUPE_EN
        assert presets.ph66_model("de") == presets.P3CUPE_MLS7
        assert presets.MODELS[presets.MBFA_LATIN_BENCHMARK] == "std"
        assert set(presets.LANGUAGE_MODELS.values()) <= set(presets.MODELS)

    def test_model_is_found_in_the_model_dir(self, tmp_path, monkeypatch):
        monkeypatch.setenv("BFA_MODEL_DIR", str(tmp_path))
        make_release(str(tmp_path / "mbfa-latin"))
        os.makedirs(tmp_path / "not-a-model")
        assert hub.find_model("mbfa-latin") == str(tmp_path / "mbfa-latin")
        assert hub.find_model("Tabahi/mbfa-latin") == str(tmp_path / "mbfa-latin")
        assert hub.find_model("not-a-model") is None
        assert hub.resolve_model("mbfa-latin") == str(tmp_path / "mbfa-latin")   # no download

    def test_a_cached_model_is_used_without_the_network(self, tmp_path, monkeypatch):
        """Every file in the cache -> that directory, and `snapshot_download` is never called."""
        import huggingface_hub
        monkeypatch.delenv("BFA_MODEL_DIR", raising=False)
        monkeypatch.chdir(tmp_path)                       # no ./models here either
        snapshot = tmp_path / "snapshot"
        make_release(str(snapshot))
        monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache",
                            lambda repo_id, name, revision=None: str(snapshot / name))
        monkeypatch.setattr(huggingface_hub, "snapshot_download",
                            lambda *a, **k: pytest.fail("asked the Hub for a cached model"))
        assert hub.resolve_model("mbfa-latin", verbose=0) == str(snapshot)

    def test_a_missing_model_is_downloaded_once_and_quietly(self, tmp_path, monkeypatch, capsys):
        import huggingface_hub
        monkeypatch.delenv("BFA_MODEL_DIR", raising=False)
        monkeypatch.chdir(tmp_path)
        snapshot = tmp_path / "snapshot"
        make_release(str(snapshot))
        calls = []
        monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache",
                            lambda repo_id, name, revision=None: None)
        monkeypatch.setattr(huggingface_hub, "snapshot_download",
                            lambda repo_id, **k: calls.append(repo_id) or str(snapshot))
        assert hub.resolve_model("mbfa-latin", verbose=0) == str(snapshot)
        assert capsys.readouterr().out == ""
        assert hub.resolve_model("mbfa-latin", verbose=1) == str(snapshot)
        assert "Downloading the model Tabahi/mbfa-latin" in capsys.readouterr().out
        assert calls == ["Tabahi/mbfa-latin"] * 2

    def test_an_existing_path_resolves_to_itself(self, latin_ckpt):
        assert hub.resolve_model(latin_ckpt) == latin_ckpt

    def test_model_name_loads_from_the_model_dir(self, tmp_path, monkeypatch):
        monkeypatch.setenv("BFA_MODEL_DIR", str(tmp_path))
        make_release(str(tmp_path / "mbfa-latin"))
        aligner = BFA(model_name="mbfa-latin", device="cpu")
        assert (aligner.phoneme_set, aligner.inventory.lang_group) == ("std", "latin")


if __name__ == "__main__":
    pytest.main([__file__])
