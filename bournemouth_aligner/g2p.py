"""
ZerZabar, the std phoneme set's G2P library: the ONE module of BFA that imports it.

https://github.com/tabahi/zerzabar is a pip dependency. It holds the label tables every p4mbfa
model was trained against (the gold inventory and the language groups' token lists)
and reads text: pronunciation dictionaries first, then one neural model per language group.
It downloads its own models, each the first time one of its languages is phonemized.

## Which ZerZabar

`zerzabar>=X` in pyproject.toml (and requirements.txt): the oldest release BFA works with, moved by
`tools/upgrade_zerzabar.py`, which also runs the tests. Any newer one is accepted. Its models are
not pinned either: ZerZabar loads the newest on the Hub (`main`), and huggingface_hub fetches a newer file when the Hub has one and
is reachable, else uses the cached one.

    $ZERZABAR_MODELS     a local models folder, instead of the Hub
    $ZERZABAR_REVISION   a branch, tag or commit of the models, instead of the newest
"""

import os
import re

import zerzabar
from zerzabar import (ipa, lang_codes, lang_group_inventory, phoneme_features,
                      phoneme_inventory_gold)
from zerzabar import marks as _marks
from zerzabar import pins as _pins
from zerzabar import text_normalization as _tn
from zerzabar import word_segmentation

from . import hub

__all__ = ["FALLBACK_GROUP", "RARE", "PinError", "G2PLanguageError", "canonical_code", "dot_is_ordinal",
           "get_g2p", "has_markup", "ipa", "label", "lang_codes", "lang_group_inventory", "parse_pins",
           "phoneme_features", "phoneme_inventory_gold", "prepare", "split", "to_local", "tokens_of",
           "word_segmentation"]

# BFA's code for a language no model knows by name. ZerZabar's fallback model reads it from
# the spelling alone, and calls it 'und' (BCP 47: undetermined).
RARE = "rare"

# The `lang_group` of a model that belongs to no language group (`mbfa-fallback`): its tokens are
# the gold inventory itself, so it takes any language. ZerZabar has no group of this name.
FALLBACK_GROUP = "fallback"

# Languages ZerZabar's models read but `lang_codes.bcp47_to_tag` has no tag for, since CharsiuG2P
# never had them: every spelling BFA takes -> the canonical code.
NO_TAG = {"ps": "ps", "pus": "ps"}          # Pashto

PinError = _pins.PinError

# One loaded G2P per (models folder, revision, device, cache size), shared by every aligner
# that has no pins of its own: pins are the G2P's state, and must not leak between aligners.
_SHARED = {}


class G2PLanguageError(ValueError):
    """The installed ZerZabar release has no model that reads this language."""


def canonical_code(lang):
    """
    A language code in any case and spelling ('en-us', 'deu', 'pus') -> BCP 47 ('en', 'de', 'ps').

    Raises:
        lang_codes.UnsupportedLanguageError: ZerZabar has no such language.
    """
    return NO_TAG.get(lang.lower()) or lang_codes.tag_to_bcp47(lang_codes.bcp47_to_tag(lang))


def get_g2p(models_dir=None, revision=None, device="cpu", cache_size=None, shared=True,
            verbose=1):
    """
    A `zerzabar.G2P`. Its models load (and download) later, language by language.

    Args:
        models_dir: a local models folder. Default: $ZERZABAR_MODELS, else the Hub.
        revision: Hub branch, tag or commit. Default: $ZERZABAR_REVISION, else the newest
            models (`main`).
        cache_size: word readings kept. None = ZerZabar's default, 0 = no limit.
        shared: False gives an instance of its own, for a caller that pins words.
    """
    if os.environ.get("BFA_G2P_DIR"):
        raise ValueError("$BFA_G2P_DIR pointed at the G2P model of BFA 2.2 and is not used any "
                         "more. Unset it; a local folder of ZerZabar models is named with "
                         "$ZERZABAR_MODELS or g2p_model_dir=.")
    models_dir = models_dir or os.environ.get("ZERZABAR_MODELS") or None
    revision = revision or os.environ.get("ZERZABAR_REVISION") or None
    key = (os.path.abspath(models_dir) if models_dir else revision, str(device), cache_size)
    if shared and key in _SHARED:
        return _SHARED[key]
    kwargs = {} if cache_size is None else {"cache_size": int(cache_size)}
    with hub.hub_output(shown=verbose >= 2):
        g = zerzabar.G2P(models_dir=models_dir, revision=None if models_dir else revision,
                         device=str(device), **kwargs)
    if shared:
        _SHARED[key] = g
    return g


def prepare(g, language, verbose=1):
    """
    Load the model that reads `language` -> `(the code to ask it with, note or None)`.

    A regional variant without a model of its own ('en-GB') is read as its base language.

    Raises:
        G2PLanguageError: no model reads it.
    """
    asked = "und" if language == RARE else language
    note = None
    try:
        code = g.resolve(asked)
    except zerzabar.UnsupportedLanguageError:
        base = asked.split("-", 1)[0]
        if base == asked or not g.supports(base):
            raise G2PLanguageError(
                f"no G2P model reads '{language}': this release of the ZerZabar models "
                f"({g.registry.revision or g.registry.dir}) has no "
                + ("fallback model" if not g.registry.fallback else "model for it")
                + ". Give the transcript in IPA instead (ipa=True, --ipa), which needs no "
                  "G2P.") from None
        code = g.resolve(base)
        note = f"the G2P has no '{language}' pronunciations of its own; reading it as '{code}'"
    if code == lang_codes.UND and language != RARE:
        note = (f"the G2P was not trained on '{language}': its pronunciations are guessed from "
                f"the spelling. A transcript in IPA will align better")
    repo, path = g.registry.repo, g.registry.by_lang[code][1]
    if repo and verbose >= 1 and hub.cached(repo, (path,), g.registry.revision) is None:
        print(f"Downloading the G2P model {repo}/{path} from the Hugging Face Hub, once ...")
    with hub.hub_output(shown=verbose >= 2):
        g.model(code)
    return code, note


# ZerZabar's markup in text: record^2 picks a reading, [[ˈɹɛd]] gives one, b!ook / sea~ / ma=214
# set stress, length and tone.
_MARKUP_CHARS = ("^", "[[", "!", "~", "=")
_PICK_RE = re.compile(r"\^\d+$")
INLINE_RE = re.compile(r"\[\[.*?\]\]", re.S)


def has_markup(text):
    return any(c in text for c in _MARKUP_CHARS)


def split(g, text, code):
    """Text with markup -> words, each keeping its own (`record^2`, `[[ˈɹɛd]]`, `b!ook`)."""
    return g.split(text, code)


def label(g, word, code):
    """A word of `split` -> as the output shows it: record^2 and b!ook as record and book.
    `[[ipa]]` stays as written: it has no spelling."""
    if not has_markup(word) or INLINE_RE.fullmatch(word):
        return word
    return _marks.extract(_PICK_RE.sub("", word), g.tones(code))[0]


def tokens_of(lang_group):
    """The token list of a language group's model, or of the fallback model."""
    if lang_group == FALLBACK_GROUP:
        return list(phoneme_inventory_gold.TOKENS)
    return lang_group_inventory.tokens(lang_group)


def to_local(gold_ph, lang_group):
    """Gold ids -> `(ids in the group's token list, how many fell outside it)`. A token outside
    the list becomes `<unk>`. By group, not by language: any language can be aligned with any
    group's model (`RARE`). The fallback model takes the gold ids as they are."""
    if lang_group == FALLBACK_GROUP:
        return [int(g) for g in gold_ph], 0
    rec = lang_group_inventory.inventory(lang_group)
    table = rec["gold_to_local"]
    unk = rec["tokens"].index(phoneme_inventory_gold.UNK)
    gold_unk = phoneme_inventory_gold.TOKEN_INDEX[phoneme_inventory_gold.UNK]
    local = [int(table[g]) for g in gold_ph]
    return local, sum(1 for g, i in zip(gold_ph, local) if i == unk and g != gold_unk)


def dot_is_ordinal(language):
    """True where "9." before a word is an ordinal (German "am 9. Mai")."""
    return language in _tn.DOT_ORDINAL or language.split("-", 1)[0] in _tn.DOT_ORDINAL


def parse_pins(pins, language):
    """
    The user's pronunciations -> a list of `(language, word, ipa)`.

    `pins` is a pin file (tab-separated: language, word, IPA; `#` comments), a dict
    `{word: ipa}` for `language`, a dict `{language: {word: ipa}}`, or a list of any of these
    and of `(language, word, ipa)` tuples.
    """
    if not pins:
        return []
    if isinstance(pins, (str, os.PathLike)):
        out = []
        for n, row in _pins.read_pin_file(os.fspath(pins)):
            if isinstance(row, PinError):
                raise PinError(f"{os.fspath(pins)}:{n}: {row}")
            out.append(row)
        return out
    if isinstance(pins, dict):
        out = []
        for key, value in pins.items():
            if isinstance(value, dict):
                out.extend((key, word, ipa_) for word, ipa_ in value.items())
            else:
                out.append((language, key, value))
        return out
    if isinstance(pins, tuple) and len(pins) == 3 and all(isinstance(p, str) for p in pins):
        return [pins]
    return [row for item in pins for row in parse_pins(item, language)]
