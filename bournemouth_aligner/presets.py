"""
Phoneme set + language -> model.

BFA runs one of two stacks, chosen by `phoneme_set`:

    "std"   (default)  ZerZabar phonemes      ->  a p4mbfa model, ONE PER LANGUAGE GROUP
    "ph66"             espeak-ng + ph66       ->  a p3cupe model: English, or English + 7

The pairing is fixed: a p4mbfa head emits one language group's token list and a p3cupe head
emits ph66, so neither can decode the other's phoneme sequences. The names below are the ONE
place a model name appears. `core.py` never special-cases a name, so renaming a model is an
edit here and nowhere else.

Every name is a Hugging Face repository of the `Tabahi` account (`hub.resolve_model`
downloads its config.json + model.safetensors on first use), published from the models
repository by `p4mbfa/export_hf.py`; `p4mbfa/hf_release.yaml` there records which training
run each one is and why it was chosen.

### std / p4mbfa

A language belongs to exactly one language group (by script; `zerzabar.lang_codes`), and a
group with no entry in `P4MBFA_MODELS` cannot be aligned with the std set yet -
`get_std_preset` raises and names `phoneme_set="ph66"` as the way through.

    latin       mbfa-latin        FLEURS, 36 languages, trained at the most noise (0.05)
      English   mbfa-english      LibriTTS, 9.1 h of English
    cyrillic    mbfa-cyrillic     FLEURS: be bg hr kk mk ru sr uk
    cjk         mbfa-cjk          FLEURS: cmn yue
    japanese    mbfa-japanese     FLEURS: ja
    vietnamese  mbfa-vietnamese   FLEURS: vi
    thai_khmer  mbfa-thai         FLEURS: th (Khmer is excluded from the std set)
    abjad       mbfa-abjad        FLEURS: ar fa ps sd ur
    brahmic     mbfa-brahmic      FLEURS: hi or ta
    other_alphabetic  mbfa-other-alphabetic  FLEURS: am el hy ka ko

English is the one language with a model of its own beside its group's (`LANGUAGE_MODELS`). The
two have the same tokens, but `mbfa-english` has only heard English: it is not for the group's
other languages.

A group's other member languages (Sanskrit in brahmic, Kurdish, Uyghur and Syriac in abjad, Ancient Greek
in other_alphabetic, the latin languages FLEURS does not have) are aligned by the group's model without having been trained on.

Two more latin models are selectable by name only. `mbfa-latin-benchmark` has the best TIMIT
score of every latin run, trained at less noise (0.02); TIMIT is clean studio speech and
favours it, and `mbfa-latin` is the one meant for real recordings, so the presets use that.
`mbfa-latin-noEnglish` was trained without English (35 languages): it is there to test transfer
to a language a model never heard.
`mbfa-urdu`, also by name only, is `mbfa-abjad` fine-tuned on Urdu; the two score the same.

`mbfa-fallback` holds every phoneme of the gold inventory and was trained on 63 languages. It
aligns lang='rare', and any other language by name.

### ph66 / p3cupe

    CUPE-3-en        English, LibriSpeech 500 h           every English ph66 preset
    CUPE-3-mls7      + German, Spanish, French, Italian,  every other ph66 preset
                     Dutch, Polish, Portuguese (MLS, 100 h each)
    CUPE-3-en-base   English, LibriSpeech 500 h           by name only

`CUPE-3-mls7` is `CUPE-3-en-base` trained one more epoch on the seven MLS languages, so it is
the only p3cupe model that has heard anything but English - including the ph66 phonemes
English never uses. That makes it the model for every non-English ph66 preset: espeak-ng will
phonemize any language it knows into ph66, and for a language outside those seven
`get_preset` says the model was not trained on it. It is not the English choice: the MLS
epoch cost about two points of TIMIT f1@25 (76.0 -> 74.2).

`CUPE-3-en` and `CUPE-3-en-base` are two English models from the same lineage that score
within noise of each other on TIMIT (75.6 and 76.0 f1@25 on the held-out half).
`CUPE-3-en` is the preset; the other is selectable by name, like `mbfa-latin-benchmark`.
"""

from .g2p import FALLBACK_GROUP, NO_TAG, RARE, canonical_code
from .g2p import lang_codes as _lc

PHONEME_SETS = ("std", "ph66")
DEFAULT_PHONEME_SET = "std"
# The model family each phoneme set is decoded by, and back.
FAMILY_OF_SET = {"std": "p4mbfa", "ph66": "p3cupe"}
SET_OF_FAMILY = {family: name for name, family in FAMILY_OF_SET.items()}

DEFAULT_LANG = "en-us"

# --- p4mbfa models, by language group -------------------------------------------------------
P4MBFA_MODELS = {
    "latin": "mbfa-latin",
    "cyrillic": "mbfa-cyrillic",
    "cjk": "mbfa-cjk",
    "japanese": "mbfa-japanese",
    "vietnamese": "mbfa-vietnamese",
    "thai_khmer": "mbfa-thai",
    "abjad": "mbfa-abjad",
    "brahmic": "mbfa-brahmic",
    "other_alphabetic": "mbfa-other-alphabetic",
    # `burmese` cannot be trained until ZerZabar gives it an inventory (it holds only the
    # four special tokens).
}
# The latin model that scores best on TIMIT. Not a preset - pass it as `model_name`.
MBFA_LATIN_BENCHMARK = "mbfa-latin-benchmark"
# The latin recipe without English, for transfer tests. Not a preset - pass it as `model_name`.
MBFA_LATIN_NOENGLISH = "mbfa-latin-noEnglish"
# English only, on the latin tokens: the preset of English.
MBFA_ENGLISH = "mbfa-english"
# mbfa-abjad fine-tuned on Urdu. By name only.
MBFA_URDU = "mbfa-urdu"
# Languages whose preset is a model of their own, not their group's. By canonical code.
LANGUAGE_MODELS = {"en": MBFA_ENGLISH, "en-GB": MBFA_ENGLISH}
# One model for every language, on the gold tokens. It aligns lang='rare'; for a language with a
# model of its own, pass it as `model_name`.
MBFA_FALLBACK = "mbfa-fallback"

# --- p3cupe models --------------------------------------------------------------------------
P3CUPE_EN = "CUPE-3-en"
# Seven MLS languages on top of English: the ph66 model for everything that is not English.
P3CUPE_MLS7 = "CUPE-3-mls7"
# The root of the English lineage. Not a preset - pass it as `model_name`.
P3CUPE_EN_BASE = "CUPE-3-en-base"

# Every published model, with the phoneme set it decodes.
MODELS = {**{name: "std" for name in (*P4MBFA_MODELS.values(), MBFA_LATIN_BENCHMARK,
                                        MBFA_LATIN_NOENGLISH, MBFA_ENGLISH, MBFA_URDU,
                                        MBFA_FALLBACK)},
          **{name: "ph66" for name in (P3CUPE_EN, P3CUPE_MLS7, P3CUPE_EN_BASE)}}

# --- decoder defaults -----------------------------------------------------------------------
# Decoder settings BFA decodes with unless the caller passes its own, by phoneme set, so every
# model of a set gets them - the language-group models still to come included. They sit on top
# of the `decoder` record a checkpoint carries (β 30, W 17 for every released model, the values
# its training targets were built with); whatever is not listed here stays the checkpoint's.
# The same for every model. W 33 won a decode-time sweep on TIMIT + Buckeye for every model.
# β 15 is chosen for conversational speech, the target use: on full Buckeye it beats β 30 for
# every model scored (F1@25 +0.2 to +1.6), while on read speech (TIMIT) the two are within
# about half a point. β 0 does better still on conversational speech for the ph66 models at
# 25 ms, but costs them 4-11 points at 10 ms on read speech and degrades more when the
# transcript is wrong.
#   boundary_bonus_weight      β, nats per standard deviation of local acoustic change
#   boundary_contrast_frames   W, frames of the moving average that change is measured against
#
# Pauses and non-speech (2.1.0). Tuned on the hand-reviewed Common Voice en set (real
# microphones: breath, lip and tongue clicks at the clip edges); see `segmental/aligner.py`.
#   boundary_bonus_cap         the onset bonus's z-score is clipped here. Unclipped, the clip's
#                              biggest change (often a click or a breath onset before the first
#                              word) outbids the posteriors and drags a phone onto the noise
#   class_prior_scale          the hybrid-HMM prior scale (1 = the plain scaled likelihood)
#   word_sil                   an optional SIL at every word boundary, not only at punctuation
#   word_sil_frames            its soft minimum duration, frames
#   word_sil_cost              nats a visit to one costs
#   sil_bonus                  whether entering a SIL collects the onset bonus
#   energy_weight, energy_db   vowels/sonorants lose energy_weight nats per 10 dB a frame lies
#                              below -energy_db relative to the clip's speech level
#   energy_db_fric             the same depth for fricatives, affricates and h (None = never);
#                              stops are never penalised (their closure is silence)
#   voicing_weight/_threshold  vowels/sonorants lose voicing_weight nats per 0.1 a frame's
#                              periodicity lies under the threshold (breath, smacks, clicks)
#   click_penalty              nats per frame a phone of the text pays on an isolated click
#                              (nonspeech.click_frames: <= 100 ms, >= 50 ms quiet before,
#                              >= 20 ms after, peak click_max_level_db under speech); None = off
#   filler_penalty, filler_db  on frames quieter than -filler_db, SIL may take whatever class
#                              the model prefers at filler_penalty nats (None = off)
_NONSPEECH_DEFAULTS = {
    "boundary_bonus_cap": 2.0, "class_prior_scale": 1.0, "word_sil": True,
    "word_sil_frames": 4, "word_sil_cost": 0.0, "sil_bonus": False,
    "energy_weight": 2.0, "energy_db": 25.0, "energy_db_fric": 40.0,
    "filler_penalty": 3.0, "filler_db": 25.0,
    "voicing_weight": 0.5, "voicing_threshold": 0.4,
    "click_penalty": None, "click_max_level_db": 10.0,
}
# Long recordings (2.2, segmental/longform.py). A segment longer than `long_window_s` is decoded
# in windows of at most that long, cut only in a silence between words; shorter ones are
# decoded in one pass as before. 300 s keeps a decode within about 2.1 GB (CUPE-3-en) and 3.7 GB
# (mbfa-latin) of RAM, for machines with 8 GB in all. None decodes every segment in one pass.
#   long_window_s              the window limit, seconds
#   break_conf                 a silence is a trusted place to cut when the mean confidence (peak
#                              posterior) of the 10 phones on each side is at least this. Per
#                              model family, because the two are not on one scale; fitted on
#                              YouTube vlogs with CUPE-3-en and mbfa-latin (paln-for-bfa22.md)
_LONG_DEFAULTS = {"long_window_s": 300.0}
# The VAD (2.2, `bournemouth_aligner.huffvad`): a small packaged frame classifier for speech /
# silence / breath / other noise. Switched with BFA(vad=, vad_noise=, vad_trails=, vad_breath=);
# a switch that is off sets its strength here to 0.
#   vad_noise_weight           every class but SIL loses this many nats per nat of confidence
#                              the VAD has that a frame is not speech (`shape_emissions`), so a
#                              click or a breath no longer pulls a phone onto it. 0 = off, and
#                              the VAD is not run unless another vad_* setting needs it
#   vad_noise_threshold        the log odds of non-speech above which the term starts
#   vad_trail_ms              after decoding, a text phone that ends at a pause may grow over
#                              frames the VAD calls speech, up to this long (0 = off). Only
#                              where that speech stops inside the pause, so a pause the VAD
#                              hears as speech all the way (babble, music) is left alone;
#                              the end of the segment counts as such a stop.
#                              Onsets never move
#   vad_trail_threshold       the log odds of speech a frame needs to count for that
#   vad_breath                 label `breath` the stretches of a pause the VAD calls breath
#                              (after decoding; the text's phones are never moved). Set by
#                              BFA(vad_breath=...) / set_vad(), not through decoder=
#   vad_breath_prob            how sure the VAD must be (its top class, at least this likely)
#   vad_breath_min_ms          and for how long
_VAD_DEFAULTS = {
    "vad_noise_weight": 2.0, "vad_noise_threshold": 0.0,
    "vad_trail_ms": 500.0, "vad_trail_threshold": 2.0,
    "vad_breath": False, "vad_breath_prob": 0.7, "vad_breath_min_ms": 200.0,
}
DECODER_DEFAULTS = {
    "ph66": {"boundary_bonus_weight": 15.0, "boundary_contrast_frames": 33,
             **_NONSPEECH_DEFAULTS, **_LONG_DEFAULTS, **_VAD_DEFAULTS, "break_conf": 0.558},
    "std": {"boundary_bonus_weight": 15.0, "boundary_contrast_frames": 33,
            **_NONSPEECH_DEFAULTS, **_LONG_DEFAULTS, **_VAD_DEFAULTS, "break_conf": 0.281},
}


def decoder_defaults(phoneme_set):
    """The decoder settings BFA puts over a checkpoint's own for this phoneme set, as a dict."""
    return dict(DECODER_DEFAULTS.get(resolve_phoneme_set(phoneme_set), {}))


# espeak-ng language codes the ph66 mapper covers. Tonal languages (cmn, yue, vi, th) and
# distant families (ja, ko, Bantu) are out of scope for this mapper, not merely untrained.
ENGLISH_LANGS = {
    "en-us", "en", "en-gb", "en-029", "en-gb-x-gbclan", "en-gb-x-rp", "en-gb-scotland",
    "en-gb-x-gbcwmd",
}

SUPPORTED_LANGS = ENGLISH_LANGS | {
    # Germanic / Romance / Slavic and their neighbours
    "de", "nl", "af", "lb", "da", "sv", "nb", "is",
    "fr", "fr-be", "fr-ch", "es", "es-419", "it", "pt", "pt-br", "ca", "an", "ro", "la",
    "pl", "cs", "sk", "sl", "hr", "bs", "sr", "mk", "bg", "ru", "ru-lv", "uk", "be",
    # Celtic, Baltic, Uralic
    "ga", "gd", "cy", "lv", "lt", "et", "hu", "fi",
    # Indo-Iranian, Hellenic, Armenian, Albanian
    "hi", "bn", "ur", "pa", "gu", "mr", "ne", "as", "or", "si", "kok", "sd",
    "fa", "fa-latn", "ku", "el", "hy", "hyw", "sq",
    # Turkic, Semitic, Dravidian, Kartvelian, isolates, constructed
    "tr", "az", "kk", "ky", "uz", "tt", "tk", "ba",
    "ar", "he", "am", "mt", "ta", "te", "kn", "ml", "ka", "eu", "qu",
    "id", "ms", "eo", "ia", "io", "lfn",
}

# The languages `P3CUPE_MLS7` was trained on besides English (base language of the code).
MLS7_LANGS = {"de", "es", "fr", "it", "nl", "pl", "pt"}

# espeak-ng and locale spellings that are not BCP 47 codes ZerZabar knows, so one `lang`
# works in both phoneme sets. Everything else is resolved by `lang_codes.bcp47_to_tag`, which
# is case-insensitive, so 'en-us', 'pt-br' and 'en-gb' need no entry here.
_STD_LANG_ALIASES = {
    "en-029": "en", "en-gb-x-rp": "en-GB", "en-gb-scotland": "en-GB",
    "en-gb-x-gbclan": "en-GB", "en-gb-x-gbcwmd": "en-GB",
    "fr-fr": "fr", "fr-be": "fr", "fr-ch": "fr", "ru-lv": "ru",
    "hyw": "hy-west", "an": "arg", "zh-cn": "zh", "zh-tw": "zh-Hant", "sv-se": "sv",
    "ga-ie": "ga",
}


# Any language BFA has no code for, under one name (`g2p.RARE`). The G2P's fallback model reads
# it from the spelling, or the transcript is in IPA; the aligner model is `MBFA_FALLBACK`
# unless the caller names another (`model_name='mbfa-abjad'`).
_RARE_SPELLINGS = {RARE, "unknown", "und"}


class UnsupportedLanguageError(ValueError):
    """The requested language cannot be aligned with the requested phoneme set."""


def resolve_phoneme_set(phoneme_set=None):
    """The phoneme set to use: `phoneme_set` checked against `PHONEME_SETS`, None = the default."""
    if phoneme_set is None:
        phoneme_set = DEFAULT_PHONEME_SET
    if phoneme_set not in PHONEME_SETS:
        raise ValueError(f"unknown phoneme_set {phoneme_set!r}; expected one of {PHONEME_SETS}")
    return phoneme_set


def effective_lang(preset, lang):
    """
    The language a `(preset, lang)` pair means.

    `lang` is only overridden while it is still the default, so an explicit `lang=` always wins
    over the preset's language.
    """
    if preset and (not lang or lang == DEFAULT_LANG):
        return preset
    return lang or DEFAULT_LANG


def normalize_std_lang(lang):
    """
    Any language code BFA accepts -> `(canonical BCP 47 code, note)` for the std phoneme set.

    Accepts BCP 47 in any case ('en-us', 'pt-br', 'zh-Hant'), ISO 639-3 ('cmn', 'deu'), and
    the espeak-ng spellings the ph66 set takes ('fr-be', 'hyw'). `note` is None, or a
    sentence saying a regional variant was replaced by the nearest one the G2P has. 'rare'
    (or 'unknown', 'und') is any language without a code here, and stays 'rare'.

    Raises:
        UnsupportedLanguageError: the G2P was not trained on this language.
    """
    asked = (lang or "").strip()
    if asked.lower() in _RARE_SPELLINGS:
        return RARE, None
    code, note = _STD_LANG_ALIASES.get(asked.lower(), asked), None
    try:
        found = canonical_code(code)
    except _lc.UnsupportedLanguageError:
        base = code.split("-", 1)[0]
        try:
            found = canonical_code(base) if base != code else None
        except _lc.UnsupportedLanguageError:
            found = None
        if found is None:
            raise UnsupportedLanguageError(
                f"'{asked}' is not covered by the 'std' phoneme set. Use lang='{RARE}' to align "
                f"it as a rare language (best with a transcript in IPA), or phoneme_set='ph66' "
                f"(espeak-ng + p3cupe).") from None
        note = (f"'{asked}' has no variant of its own in the std phoneme set; using "
                f"'{found}'")
    return found, note


def std_lang_group(lang):
    """Canonical std language code -> its language group ('latin', 'cjk', ...)."""
    return FALLBACK_GROUP if lang == RARE else _lc.lang_group(lang)


def get_std_preset(lang):
    """
    Resolve a language to `(model_name, canonical_lang, lang_group, note)` for the std set.

    Raises:
        UnsupportedLanguageError: the language is outside ZerZabar's groups, is on its exclusion
            list, or its language group has no p4mbfa model yet.
    """
    code, note = normalize_std_lang(lang)
    group = std_lang_group(code)
    if code == RARE:
        return MBFA_FALLBACK, code, group, (
            f"aligning a rare language with {MBFA_FALLBACK}; if one language group's sounds "
            f"are close to it, its model can be named instead, e.g. model_name='mbfa-abjad'")
    if _lc.is_excluded(code):
        raise UnsupportedLanguageError(
            f"'{lang}' is excluded from the 'std' phoneme set for now "
            f"({_lc.EXCLUDED_ISO[_lc.normalize_iso(code)]}). Use lang='{RARE}' to align "
            f"it as a rare language, or phoneme_set='ph66' if espeak-ng covers it.")
    model_name = LANGUAGE_MODELS.get(code) or P4MBFA_MODELS.get(group)
    if model_name is None:
        raise UnsupportedLanguageError(
            f"'{lang}' belongs to the '{group}' language group, which has no p4mbfa "
            f"model yet (available: {', '.join(sorted(P4MBFA_MODELS))}). Pass "
            f"ckpt_path=... if you have one, or use phoneme_set='ph66' (espeak-ng + p3cupe).")
    return model_name, code, group, note


def std_languages():
    """`{lang_group: [BCP 47 codes]}` for the groups that have a model."""
    out = {}
    for group in P4MBFA_MODELS:
        tags = [t for t, iso in _lc.TAG_TO_ISO.items()
                if _lc.ISO_TO_LANG_GROUP.get(iso) == group and iso not in _lc.EXCLUDED_ISO]
        out[group] = sorted({_lc.tag_to_bcp47(t) for t in tags}
                            | {c for c in NO_TAG.values() if _lc.lang_group(c) == group})
    return out


def ph66_model(lang):
    """The p3cupe model for an espeak-ng language code: English or everything else."""
    return P3CUPE_EN if (not lang or lang.lower() in ENGLISH_LANGS) else P3CUPE_MLS7


def get_preset(preset="en-us", lang='en-us'):
    """
    Resolve a ph66 language preset to `(model_name, lang, note)`.

    `lang` is only overridden when it is still the default, so an explicit `lang=` always wins
    over the preset's language. English presets get `P3CUPE_EN`; every other preset gets
    `P3CUPE_MLS7`. `note` is None, or a warning for the caller to show: the language is not
    one of the seven that model was trained on, or not one the ph66 mapper covers at all.
    """
    if preset and lang == 'en-us':
        lang = preset

    model_name, note = ph66_model(preset), None
    if model_name == P3CUPE_MLS7 and preset.lower().split("-", 1)[0] not in MLS7_LANGS:
        note = (f"the ph66 model ({P3CUPE_MLS7}) was not trained on '{preset}' (it knows "
                f"English and {', '.join(sorted(MLS7_LANGS))}); its phonemes are aligned by "
                f"their nearest sounds in those. The default phoneme set (phoneme_set='std') "
                f"has models trained on more languages.")
        if preset not in SUPPORTED_LANGS:
            note += (f" '{preset}' is also outside the ph66 mapper's language list: espeak-ng "
                     f"will still phonemize it, but tonal languages and distant families are "
                     f"not covered.")
    return model_name, lang, note
