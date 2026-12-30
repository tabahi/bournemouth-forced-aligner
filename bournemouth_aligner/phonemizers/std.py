"""
The std phoneme set: the labels the p4mbfa models were trained on, written by ZerZabar.

Text goes through three stages, all of them the `zerzabar` library's (see `..g2p`):

    text -> words -> IPA                  a pin, the dictionary, the word rules, or the neural
                                          model, whichever knows the word first; split into
                                          phonemes + tone / stress / length layers
         -> gold_ph                       one closed inventory of tokens, all languages
         -> local_ph                      re-indexed into a LANGUAGE GROUP's token list

`local_ph` is what a p4mbfa `ph_head` emits, so it is the sequence the aligner decodes. A
phoneme can back off to two tokens (ʈ͡ʂ -> ʈ ʂ), so every per-phoneme layer is expanded to line
up with it, one entry per token.

## What is different from ph66

  - Silence at punctuation is optional. Like ph66, a SIL is written at every pause mark (Latin,
    and the script-specific marks of CJK, Arabic, Brahmic, Ethiopic, Armenian, Burmese, Khmer and Greek) by
    default (`punctuation_sil=True`): without one a pause is swallowed by the phone next to
    it. The aligner may skip any SIL at no cost, so this only offers the path a place to put a
    pause. The p4mbfa models were trained on sequences with none inside a segment;
    `punctuation_sil=False` reproduces that. An explicit `<SIL>` is always honoured.
  - A number is read out and stays one word: "1984" is aligned as one word, "nineteen
    eighty-four". Words keep the case they were written in, since case tells an acronym from a
    word (US, us). Currency and other symbols are not read.
  - A language's G2P model (3-100 MB) is loaded on the first call that needs it, not at
    construction - a caller that only ever passes pre-phonemized segments never pays for it.

## A language with no name here

`language='rare'` is any language BFA has no code for. The fallback model guesses the
pronunciation from the spelling, or, better, the transcript is already in IPA and no G2P is
used. The labels go into whichever token list the aligner model has (`lang_group`): the gold
tokens for `mbfa-fallback`, the default, or a language group's list for a model named instead.
"""

import re

from .. import g2p as _g2p
from ..g2p import lang_codes as _lc
from ..g2p import lang_group_inventory as LGI
from ..g2p import phoneme_features as PF
from ..g2p import phoneme_inventory_gold as PI
from ..g2p import word_segmentation as _ws
from .base import Inventory
from .ipa_input import split_ipa, tidy_pauses

SIL_WORD = "<SIL>"
CONTINUED = "-"      # `eipa` of the second token of a phoneme that became two (ɔ͡ɪ -> ɔ ɪ)

# Punctuation that marks a pause, for `punctuation_sil`. Western marks only count when they end
# a token, so "3.5", "e.g" and "o'clock" are left alone; the CJK and other script-specific
# ones are never word-internal, so they count wherever they are. Left out on purpose: the
# Arabic decimal and thousands separators ٫ ٬ (they sit between digits), the Ethiopic word
# separator ፡, and the four Burmese marks read aloud as words (`word_segmentation._WORD_EXTRA`).
_SCRIPT_PAUSE_MARKS = (
    "，。！？；：、"   # CJK  ， 。 ！ ？ ； ： 、
    "،؛؟۔"                     # Arabic script  ، ؛ ؟ ۔
    "।॥"                                 # Devanagari and other Brahmic  । ॥
    "።፣፤፥፦፧"         # Ethiopic  ። ፣ ፤ ፥ ፦ ፧ (not ፡)
    "։՝"                                 # Armenian  ։ ՝
    "၊။"                                 # Burmese  ၊ ။
    "។៕"                                 # Khmer  ។ ៕
    ";"                                       # Greek question mark  ;
)
_PAUSE_RE = re.compile(r"[,.;:!?…]+(?=\s|$)|[—–]|[" + _SCRIPT_PAUSE_MARKS + r"]+")
_EXPLICIT_SIL_RE = re.compile(re.escape(SIL_WORD))

# A one- or two-digit number before its dot: with a word after it, an ordinal in the languages of
# `g2p.dot_is_ordinal` ("am 9. Mai"). Longer ones are years and amounts that end a sentence.
_SHORT_NUMBER_RE = re.compile(r"(?:^|[^\w.,])\d{1,2}$")
_WORD_AFTER_RE = re.compile(r"\s+[^\W\d]")


# The per-token layers of `phonemize_sentence`, besides `word_num`.
PER_TOKEN = ("local_ph", "gold_ph", "gold_phg", "eipa", "mipa", "tone", "stress", "length")


def with_reading(d, heteronym, k):
    """
    `d` (a `phonemize_sentence` dict) with `heteronym` (one of `d["heteronyms"]`) read as its
    reading `k` (0-based), and `d["heteronyms"]` saying so. `d` itself is not changed.
    """
    i = heteronym["word_num"]
    at = [n for n, w in enumerate(d["word_num"]) if w == i]
    a, b = (at[0], at[-1] + 1) if at else (len(d["word_num"]), len(d["word_num"]))
    layers = heteronym["tokens"][k]
    out = dict(d)
    for key in PER_TOKEN:
        out[key] = list(d[key][:a]) + list(layers[key]) + list(d[key][b:])
    out["word_num"] = list(d["word_num"][:a]) + [i] * len(layers["local_ph"]) + list(d["word_num"][b:])
    out["heteronyms"] = [dict(h, reading=k + 1) if h is heteronym else h for h in d["heteronyms"]]
    return out


def std_inventory(lang_group):
    """The label space of one language group's `ph_head` (or the fallback model's), plus the 15
    shared phoneme groups."""
    tokens = _g2p.tokens_of(lang_group)
    id_to_label = dict(enumerate(tokens))
    return Inventory(
        name=f"std/{lang_group}", phoneme_set="std", lang_group=lang_group,
        id_to_label=id_to_label,
        group_id_to_label=dict(enumerate(PF.GROUP_NAMES)),
        # A local token is a gold token under another index, so its group is the gold one.
        phoneme_id_to_group_id={i: int(PF.GROUPS.get(tok, 0)) for i, tok in id_to_label.items()},
        sil_id=tokens.index(PI.SIL), sil_group=int(PF.GROUPS.get(PI.SIL, 0)),
        pad_id=tokens.index(PI.BLANK), pad_group=0,
        phonemes_key="local_ph", groups_key="gold_phg",
        fingerprint=LGI.gold_fingerprint())


class StdPhonemizer:
    """
    Text -> one language group's local tokens.

    Args:
        language: canonical BCP 47 code (`presets.normalize_std_lang` produces one), or 'rare'.
        lang_group: the aligner model's. 'fallback' writes the gold tokens for any language;
            another group's list is only used for 'rare', every other language has its own.
        device: torch device for the G2P models.
        model_dir: a local folder of ZerZabar models. Default: $ZERZABAR_MODELS, else the Hub.
        revision: a branch, tag or commit of the models on the Hub. Default: the newest (`main`).
        cache_size: word readings the G2P keeps. None = ZerZabar's default (500k), 0 = unbounded.
        pins: the user's pronunciations, see `g2p.parse_pins`.
        use_dictionary: look words up in the pronunciation dictionary first. False = the neural
            model reads every word.
        rules: read acronyms, possessives and hyphenated words by rule.
        punctuation_sil: write a SIL where the text has pause punctuation. See the module
            docstring.
        verbose: 0 silent, 1 announces one-off downloads and warns about a guessed reading,
            2 also shows the download's progress.
    """

    def __init__(self, language, lang_group=None, device="cpu", model_dir=None, revision=None,
                 cache_size=None, pins=None, use_dictionary=True, rules=True,
                 punctuation_sil=True, verbose=1):
        self.device = device
        self.model_dir = model_dir
        self.revision = revision
        self.cache_size = cache_size
        self.use_dictionary = bool(use_dictionary)
        self.rules = bool(rules)
        self.punctuation_sil = bool(punctuation_sil)
        self.verbose = verbose
        self.phonemes_ipa_key = "eipa"
        self._g2p = None
        self._code = None                       # what the G2P calls the language, once loaded
        self._pins = [(self._pin_language(lang), word, ipa)
                      for lang, word, ipa in _g2p.parse_pins(pins, language)]
        self._pinned = set()                    # languages whose pins the G2P already has
        self.set_backend(language, lang_group)

    # ------------------------------------------------------------------ language

    def set_backend(self, language, lang_group=None):
        """
        Switch language. The label space only changes when the language GROUP does, which is
        also when the caller needs a different checkpoint. 'rare' takes the `lang_group` given,
        else the current one, else 'fallback'. 'fallback' holds for every language, and stays until
        another group is given.
        """
        if lang_group is None and getattr(self, "lang_group", None) == _g2p.FALLBACK_GROUP:
            lang_group = _g2p.FALLBACK_GROUP
        if language == _g2p.RARE:
            self.language = language
            self.lang_group = lang_group or getattr(self, "lang_group", None) or _g2p.FALLBACK_GROUP
        else:
            self.language = _g2p.canonical_code(language)
            self.lang_group = (lang_group if lang_group == _g2p.FALLBACK_GROUP
                               else LGI.lang_group_of(self.language))
        self._code = None
        self.inventory = std_inventory(self.lang_group)
        # Same names the ph66 phonemizer carries, so either can be handed to old callers.
        self.phonemes_key = self.inventory.phonemes_key
        self.phoneme_groups_key = self.inventory.groups_key
        self.index_to_plabel = self.inventory.id_to_label
        self.index_to_glabel = self.inventory.group_id_to_label
        self.phoneme_id_to_group_id = self.inventory.phoneme_id_to_group_id
        # A missing segmenter package (pythainlp, fugashi, pycantonese) should fail here, once,
        # with its install line - not on the first sentence. Mandarin's word list comes with
        # its G2P model, so it has nothing to install.
        if (language != _g2p.RARE and _ws.has_segmenter(self.language)
                and not self._model_segments()):
            _ws.require_segmenter(self.language)

    def _model_segments(self):
        """True for Mandarin, which is split on the words of its G2P model's dictionary."""
        return _lc.normalize_iso(self.language) == "zho"

    # ------------------------------------------------------------------ the G2P model

    @property
    def g2p(self):
        """The `zerzabar.G2P`, with the current language's model loaded (and downloaded, the
        first time) and its pins set."""
        if self._g2p is None:
            self._g2p = _g2p.get_g2p(self.model_dir, self.revision, self.device,
                                     self.cache_size, shared=not self._pins,
                                     verbose=self.verbose)
        if self._code is None:
            self._code, note = _g2p.prepare(self._g2p, self.language, self.verbose)
            if note and self.verbose >= 1:
                print(f"WARN: {note}")
            if self._code not in self._pinned:
                for lang, word, ipa in self._pins:
                    if self._pin_applies(lang):
                        self._pin(self._g2p, word, ipa)
                self._pinned.add(self._code)
        return self._g2p

    def _pin(self, g2p, word, ipa, **kwargs):
        try:
            g2p.pin(self._code, word, ipa, **kwargs)
        except _g2p.PinError as e:
            raise _g2p.PinError(f"pin {word!r} = {ipa!r} ({self.language}): {e}") from None

    @staticmethod
    def _pin_language(lang):
        """A pin's language as BFA spells it; one BFA does not know is kept, and never used."""
        from ..presets import UnsupportedLanguageError, normalize_std_lang
        try:
            return normalize_std_lang(lang)[0]
        except UnsupportedLanguageError:
            return lang

    def _pin_applies(self, lang):
        # 'en' pins also serve 'en-GB', which has no model of its own.
        return lang in (self.language, self._code)

    def pin(self, word, ipa):
        """
        Fix the pronunciation of `word` in the current language, replacing an earlier pin. A
        word with capitals matches only as written ("GIF"); one without matches any case.
        Raises `PinError` for a sound the language's G2P model has no token for.
        """
        if not self._pins:
            self._g2p, self._code = None, None      # leave the shared instance to the others
            self._pinned = set()
            g2p = _g2p.get_g2p(self.model_dir, self.revision, self.device, self.cache_size,
                               shared=False, verbose=self.verbose)
            self._g2p = g2p
        self._pin(self.g2p, word, ipa, replace=True)
        self._pins = [p for p in self._pins if p[:2] != (self.language, word)]
        self._pins.append((self.language, word, ipa))

    def unpin(self, word):
        """Drop the pin of `word` in the current language, if there is one."""
        if any(w == word and self._pin_applies(lang) for lang, w, _ in self._pins):
            self.g2p.unpin(self._code, word)
            self._pins = [p for p in self._pins
                          if not (p[1] == word and self._pin_applies(p[0]))]

    @property
    def _reading(self):
        return {"dictionary": self.use_dictionary, "rules": self.rules}

    # ------------------------------------------------------------------ text

    def _split(self, text):
        """
        Text -> a list of items, each a word (str) or None for a silence.

        The text is cut at explicit `<SIL>` tokens, and at pause punctuation when
        `punctuation_sil` is on; each piece is word-segmented by ZerZabar, which is what handles the unspaced scripts (th, ja, zh, yue).
        """
        marked = _EXPLICIT_SIL_RE.sub("\x00", text)
        if self.punctuation_sil:
            marked = self._mark_pauses(marked)
        if self._model_segments():
            self.g2p                            # its dictionary is the segmenter's word list
        code = _lc.UND if self.language == _g2p.RARE else self.language
        markup = _g2p.has_markup(marked)
        items = []
        for piece in marked.split("\x00"):
            items.extend(_g2p.split(self.g2p, piece, self._code) if markup
                         else _ws.segment(piece, code, lower=False))
            items.append(None)
        items.pop()                                   # no silence after the last piece
        # A cut with no word on one side of it is a silence at the edge of the segment, or two
        # marks in a row. The aligner already pads an optional SIL onto both ends, so keep one
        # between words and drop the rest.
        out = []
        for item in items:
            if item is None and (not out or out[-1] is None):
                continue
            out.append(item)
        while out and out[-1] is None:
            out.pop()
        return out

    def _mark_pauses(self, text):
        """`text` with every pause mark replaced by a NUL, but not the dot of an ordinal nor
        anything inside `[[ipa]]`."""
        ordinals = _g2p.dot_is_ordinal(self.language)
        inline = [m.span() for m in _g2p.INLINE_RE.finditer(text)] if "[[" in text else ()

        def mark(m):
            if any(a <= m.start() < b for a, b in inline):
                return m.group()
            if (ordinals and m.group() == "." and _SHORT_NUMBER_RE.search(text[:m.start()])
                    and _WORD_AFTER_RE.match(text, m.end())):
                return m.group()
            return "\x00"
        return _PAUSE_RE.sub(mark, text)

    def phonemize_sentence(self, text):
        """
        Phonemize one sentence into the language group's local tokens.

        Returns a dict. One entry per TARGET TOKEN, all the same length:
            local_ph   token id in the language group's list (what the aligner decodes)
            gold_phg   phoneme group id (15 groups, shared by every language)
            gold_ph    the same token's id in the gold inventory
            eipa       the IPA phoneme the G2P wrote, before any backoff; "-" on the second
                       token of a phoneme that became two
            mipa       the token's own label (differs from eipa where a phoneme backed off)
            tone, stress, length   the phoneme's layers (0 = none / short)
            word_num   index into `words`
        Per sentence:
            words, text, lang, lang_group, phoneme_set
            ipa_source     per word, what its reading came from: 'pin', 'lexicon', 'spelled',
                           'possessive', 'compound', 'number', 'context', 'model', 'marker' (word^2),
                           'inline' ([[ipa]]), '' for a silence or a word with nothing to read
            n_folded       tokens outside the language group's list, now `<unk>`
            gold_unmapped  IPA segments with no gold mapping at all
        """
        items = self._split(text)
        spoken = [i for i, w in enumerate(items) if w is not None]
        if not spoken:
            return self._assemble(text, items, self._empty_layers(), [], [])
        g2p = self.g2p
        # A pause goes in as an empty word, which has no phonemes: a Slavic preposition then does
        # not take the voicing of a word on the other side of it ("к дому" ɡ, "к, дому" k).
        res = g2p.phonemize_words([w or "" for w in items], self._code, heteronyms_auto=False,
                                  heteronyms_warn=False, **self._reading)
        d = res.to_dict()
        number = {i: n for n, i in enumerate(spoken)}           # `_assemble` counts words only
        d["word_num"] = [number[i] for i in d["word_num"]]
        shown = [w and _g2p.label(g2p, w, self._code) for w in items]
        out = self._assemble(text, shown, self._expand(d), d["gold_unmapped"],
                             [d["source"][i] for i in spoken])
        # `_assemble` gives every item a word of its own, so an item's index is its word's.
        out["heteronyms"] = [self._heteronym(g2p, e, shown) for e in res.heteronyms]
        return out

    def _heteronym(self, g2p, entry, shown):
        """
        One of ZerZabar's heteronym reports -> what the output and the aligner need:
            word_num, word, readings (IPA, as ZerZabar numbers them), reading (1-based, the
            one in the token layers), by ('first': nothing chose yet, 'marker': the text did,
            'context': ZerZabar's rules for the words around it did, as English s/z in use, house)
            tokens   per reading, its token layers (PER_TOKEN); only where neither the text nor
                     ZerZabar chose, for the aligner to choose by the audio (`with_reading`)
        """
        by = entry["by"] if entry["by"] in ("marker", "context") else "first"
        out = {"word_num": entry["word_num"], "word": shown[entry["word_num"]],
               "readings": list(entry["readings"]), "reading": entry["reading"], "by": by}
        if out["by"] == "first":
            # Each reading as ZerZabar itself encodes that IPA: the same tokens in any language.
            out["tokens"] = [self._reading_layers(g2p, ipa) for ipa in entry["readings"]]
        return out

    def _reading_layers(self, g2p, ipa):
        r = g2p.phonemize_words([f"[[{ipa}]]"], self._code, heteronyms_auto=False,
                                heteronyms_warn=False).to_dict()
        layers = self._expand(r)
        layers["mipa"] = [self.inventory.id_to_label[i] for i in layers["local_ph"]]
        return {k: list(layers[k]) for k in PER_TOKEN}

    def prefetch(self, texts):
        """
        Put every word of `texts` that the G2P has not seen yet through the model in one
        batched pass, so `phonemize_sentence` on those texts only reads the word cache.

        Without it each sentence runs its own few new words through the model, which on
        a GPU is one small, mostly idle batch per segment. Words beyond the cache's size are
        left out (they would evict each other before they were read); they are phonemized
        sentence by sentence as before.
        """
        words, seen = [], set()
        for text in texts:
            for w in self._split(text):
                # a word with markup is read as the markup says, not from the cache
                if w is not None and w not in seen and not _g2p.has_markup(w):
                    seen.add(w)
                    words.append(w)
        if not words:
            return                              # never load the G2P for nothing
        g2p = self.g2p
        g2p.prefetch(words, self._code, **self._reading)

    def phonemize_ipa(self, ipa):
        """
        Phonemize a transcription that is ALREADY in IPA, without the G2P.

        Read as `ipa_input` describes: words separated by spaces, the phonemes inside a word
        need no separator (`kəmpæɹətɪvli`); spaces between phonemes also work, but then every
        phoneme counts as a word. A tie bar keeps an affricate one phoneme (`t͡ʃ`); without
        one, `tʃ` is two.
        Stress (ˈ ˌ), length (ː ˑ) and tone (tone letters ˥˦˧˨˩, or superscript Chao digits)
        are read off as their layers, exactly as the G2P's own output is. A phoneme
        outside the gold inventory backs off to its nearest neighbour, or to `<unk>`
        (listed in `gold_unmapped`).

        Returns the same dict as `phonemize_sentence`. The language only picks the language
        group: for one BFA has no code for, use 'rare' with the closest group's model.
        """
        GG = _g2p.ipa
        items = []
        phonemes, tone, stress, length, word_num = [], [], [], [], []
        for item in split_ipa(ipa, self.punctuation_sil):
            if item is None:
                items.append(None)
                continue
            d = GG.decompose_ipa(item)
            if not d["segments"]:                  # a word of nothing but marks
                continue
            wi = sum(1 for x in items if x is not None)
            items.append(item)
            for seg, tn, st, ln in zip(d["segments"], d["tone"], d["stress"], d["length"]):
                phonemes.append(seg)
                tone.append(GG.TONE_INDEX.get(GG.normalize_tone(tn), 0))
                stress.append(st)
                length.append(ln)
                word_num.append(wi)
        items = tidy_pauses(items)                    # a dropped word may leave two in a row

        gold_ph, gold_phg, count, unmapped = [], [], [], set()
        for seg in phonemes:
            mapped = PI.map_phoneme(seg)
            if mapped == [PI.UNK]:
                unmapped.add(seg)
            gold_ph.extend(PI.TOKEN_INDEX[m] for m in mapped)
            gold_phg.extend(int(PF.GROUPS.get(m, 0)) for m in mapped)
            count.append(len(mapped))
        if not phonemes:
            return self._assemble(ipa, [], self._empty_layers(), [], [])
        d = {"phonemes": phonemes, "tone": tone, "stress": stress, "length": length,
             "word_num": word_num, "gold_ph": gold_ph, "gold_phg": gold_phg,
             "gold_ph_count": count}
        return self._assemble(ipa, items, self._expand(d), sorted(unmapped),
                              ["ipa"] * len(items))

    def phonemize_gold(self, segment):
        """
        A segment that is ALREADY phonemized to gold indices - a `.gs.json` segment - into the
        same dict `phonemize_sentence` returns, without running the G2P.

        Needs `gold_ph`. `gold_ph_count`, `phonemes`, `tone`, `stress`, `length`, `word_num`
        and `words` are used when present; without a count (or the `phonemes` to recompute it
        from) the per-phoneme layers cannot be lined up with the tokens and are left empty.
        """
        gold_ph = [int(g) for g in segment["gold_ph"]]
        phonemes = segment.get("phonemes")
        count = segment.get("gold_ph_count")
        if count is None and phonemes is not None:
            count = LGI.gold_ph_count_of(phonemes)
        if count is None or sum(count) != len(gold_ph):
            count, phonemes = [1] * len(gold_ph), None
        n = len(count)

        def per_phoneme(key, default):
            values = segment.get(key)
            return list(values) if values is not None and len(values) == n else [default] * n

        d = {"gold_ph": gold_ph, "gold_ph_count": count,
             "gold_phg": segment.get("gold_phg"),
             "phonemes": list(phonemes) if phonemes is not None
             else [PI.TOKENS[g] for g in gold_ph],
             "tone": per_phoneme("tone", 0), "stress": per_phoneme("stress", 0),
             "length": per_phoneme("length", 0), "word_num": per_phoneme("word_num", 0)}
        words = list(segment.get("words") or [])
        if not words:
            words, d["word_num"] = [segment.get("text", "")], [0] * n
        layers = self._expand(d)
        out = self._assemble(segment.get("text", ""), words, layers,
                             segment.get("gold_unmapped", []), ["gold"] * len(words))
        return out

    # ------------------------------------------------------------------ layers

    def _expand(self, d):
        """Per-phoneme layers -> one entry per local token."""
        local_ph, n_folded = _g2p.to_local(d["gold_ph"], self.lang_group)
        count = d["gold_ph_count"]              # one local token per gold token
        gold_phg = d.get("gold_phg")
        if gold_phg is None or len(gold_phg) != len(d["gold_ph"]):
            gold_phg = [int(PF.GROUPS.get(PI.TOKENS[g], 0)) for g in d["gold_ph"]]
        return {
            "local_ph": local_ph,
            "gold_ph": [int(g) for g in d["gold_ph"]],
            "gold_phg": [int(g) for g in gold_phg],
            # a phoneme split over two tokens is written once, then "-", as in ph66
            "eipa": [p if k == 0 else CONTINUED for p, n in zip(d["phonemes"], count)
                     for k in range(n)],
            "tone": LGI.expand(d["tone"], count),
            "stress": LGI.expand(d["stress"], count),
            "length": LGI.expand(d["length"], count),
            "word_num": LGI.expand(d["word_num"], count),
            "n_folded": n_folded,
        }

    @staticmethod
    def _empty_layers():
        return {"local_ph": [], "gold_ph": [], "gold_phg": [], "eipa": [], "tone": [],
                "stress": [], "length": [], "word_num": [], "n_folded": 0}

    def _assemble(self, text, items, layers, gold_unmapped, sources):
        """
        Lay the tokens out in `items` order, giving each silence a token and a word of its own
        (`<SIL>`, as the ph66 phonemizer does) and renumbering `word_num` to match. `sources` is
        one `ipa_source` per word of `items`, the silences left out.
        """
        inv = self.inventory
        keys = ("local_ph", "gold_ph", "gold_phg", "eipa", "tone", "stress", "length")
        by_word = {}
        for pos, wi in enumerate(layers["word_num"]):
            by_word.setdefault(int(wi), []).append(pos)

        out = {k: [] for k in keys}
        out.update(word_num=[], words=[], ipa_source=[])
        sil = {"local_ph": inv.sil_id, "gold_ph": PI.TOKEN_INDEX[PI.SIL],
               "gold_phg": inv.sil_group, "eipa": PI.SIL, "tone": 0, "stress": 0, "length": 0}
        word_i = 0
        for item in items:
            new_index = len(out["words"])
            if item is None:
                out["words"].append(SIL_WORD)
                out["ipa_source"].append("")
                for k in keys:
                    out[k].append(sil[k])
                out["word_num"].append(new_index)
                continue
            out["words"].append(item)
            out["ipa_source"].append(sources[word_i])
            for pos in by_word.get(word_i, ()):
                for k in keys:
                    out[k].append(layers[k][pos])
                out["word_num"].append(new_index)
            word_i += 1

        out["mipa"] = [inv.id_to_label[i] for i in out["local_ph"]]
        out.update(text=text, lang=self.language, lang_group=self.lang_group,
                   phoneme_set="std", n_folded=layers["n_folded"],
                   gold_unmapped=list(gold_unmapped))
        return out
