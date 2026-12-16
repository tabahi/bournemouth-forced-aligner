"""
The std phoneme set: standard_g2p's labels, the ones the p4mbfa models were trained on.

Text goes through three stages, all of them in the vendored `standard_g2p` package:

    text -> words -> IPA (ByT5 G2P)       split into phonemes + tone / stress / length layers
         -> gold_ph                       one closed inventory of 270 tokens, all languages
         -> local_ph                      re-indexed into the language's LANGUAGE GROUP list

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
  - No text normalisation. The G2P reads one word at a time and was trained on dictionary
    entries: digits, abbreviations and symbols are not expanded the way espeak-ng expands
    them. Spell them out in the transcript.
  - The G2P model is ~1.2 GB and is loaded on the first call that needs it, not at
    construction - a caller that only ever passes pre-phonemized segments never pays for it.
"""

import contextlib
import os
import re

from .. import hub
from ..standard_g2p import lang_codes as _lc
from ..standard_g2p import lang_group_inventory as LGI
from ..standard_g2p import phoneme_features as PF
from ..standard_g2p import phoneme_inventory_gold as PI
from ..standard_g2p import word_segmentation as _ws
from .base import Inventory
from .ipa_input import split_ipa, tidy_pauses

SIL_WORD = "<SIL>"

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

# One loaded G2P per (weights directory, device): the model is ~1.2 GB, and two aligners for
# two language groups would otherwise each hold a copy of the same 100-language model.
_G2P_INSTANCES = {}

# Post-G2P corrections: language -> whole word -> the phonemes to use instead of the G2P's.
# Words are matched as `word_segmentation` writes them (lower case). The G2P reads a lone Russian
# "к" as the abbreviation of "километр". Each entry is (phonemes, phonemes when the next word
# starts with a voiced obstruent with no pause between): "к дому" is said with a /ɡ/.
_WORD_PHONES = {
    "ru": {"к": (("k",), ("ɡ",))},
}
_VOICED_OBSTRUENTS = frozenset("b bʲ d dʲ ɡ ɡʲ ɣ z zʲ ʐ ʒ ʒʲ ʑ d͡z d͡zʲ d͡ʐ d͡ʒ d͡ʑ".split())


def _apply_word_phones(d, language, items):
    """
    A `phonemize_words` result with the language's `_WORD_PHONES` applied. `items` is the
    `_split` output the words came from, where None marks a pause.
    """
    rules = _WORD_PHONES.get(language)
    if not rules or not any(w in rules for w in d["words"]):
        return d

    pause_after, n_words = set(), 0
    for item in items:
        if item is None:
            pause_after.add(n_words - 1)
        else:
            n_words += 1

    spans, gold_at = {}, 0
    for i, (wi, n) in enumerate(zip(d["word_num"], d["gold_ph_count"])):
        spans.setdefault(wi, []).append((i, gold_at, n))
        gold_at += n

    per_phoneme = ("phonemes", "tone", "stress", "length", "word_num", "gold_ph_count")
    out = {k: [] for k in per_phoneme + ("gold_ph", "gold_phg")}
    ipa = list(d["ipa"])
    for wi, word in enumerate(d["words"]):
        rule = rules.get(word)
        if rule is None:
            for i, g, n in spans.get(wi, ()):
                for k in per_phoneme:
                    out[k].append(d[k][i])
                out["gold_ph"].extend(d["gold_ph"][g:g + n])
                out["gold_phg"].extend(d["gold_phg"][g:g + n])
            continue
        next_word = spans.get(wi + 1) if wi not in pause_after else None
        voiced = bool(next_word) and d["phonemes"][next_word[0][0]] in _VOICED_OBSTRUENTS
        phones = rule[1] if voiced else rule[0]
        ipa[wi] = "".join(phones)
        for phone in phones:
            gold = PI.map_phoneme(phone)
            out["phonemes"].append(phone)
            out["tone"].append(0)
            out["stress"].append(0)
            out["length"].append(0)
            out["word_num"].append(wi)
            out["gold_ph_count"].append(len(gold))
            out["gold_ph"].extend(PI.TOKEN_INDEX[m] for m in gold)
            out["gold_phg"].extend(int(PF.GROUPS.get(m, 0)) for m in gold)

    kept = set(out["phonemes"])
    return {**d, **out, "ipa": ipa,
            "gold_unmapped": [p for p in d.get("gold_unmapped", []) if p in kept]}


def std_inventory(lang_group):
    """The label space of one language group's `ph_head`, plus the 15 shared phoneme groups."""
    tokens = LGI.tokens(lang_group)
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


@contextlib.contextmanager
def _transformers_output(shown):
    """
    transformers' loading bar and log lines on or off while the G2P model is built, then back
    to the caller's settings. Loading this checkpoint always logs that its input and output
    embeddings are not tied - true, intended, and nothing a user of BFA can act on.
    """
    from transformers.utils import logging as tf_logging
    level_was, bar_was_on = tf_logging.get_verbosity(), tf_logging.is_progress_bar_enabled()
    if not shown:
        tf_logging.set_verbosity_error()
        tf_logging.disable_progress_bar()
    try:
        yield
    finally:
        tf_logging.set_verbosity(level_was)
        (tf_logging.enable_progress_bar if bar_was_on else tf_logging.disable_progress_bar)()


class StdPhonemizer:
    """
    Text -> one language group's local tokens.

    Args:
        language: canonical BCP 47 code (`presets.normalize_std_lang` produces one).
        device: torch device for the G2P model.
        model_dir: directory already holding the G2P model. Default: $BFA_G2P_DIR, else it
            is downloaded from the Hub on first use (`hub.ensure_g2p_model`).
        cache_size: word -> IPA entries the G2P keeps. None = standard_g2p's default (500k,
            ~55 MB), 0 = unbounded.
        punctuation_sil: write a SIL where the text has pause punctuation. See the module
            docstring.
        verbose: 0 silent, 1 announces the one-off download, 2 also shows transformers'
            own output while the G2P model loads.
    """

    def __init__(self, language, device="cpu", model_dir=None, cache_size=None,
                 punctuation_sil=True, verbose=1):
        self.device = device
        self.model_dir = model_dir
        self.cache_size = cache_size
        self.punctuation_sil = bool(punctuation_sil)
        self.verbose = verbose
        self.phonemes_ipa_key = "eipa"
        self._g2p = None
        self.set_backend(language)

    # ------------------------------------------------------------------ language

    def set_backend(self, language):
        """
        Switch language. The label space only changes when the language GROUP does, which is
        also when the caller needs a different checkpoint.
        """
        self.tag = _lc.bcp47_to_tag(language)
        self.language = _lc.tag_to_bcp47(self.tag)
        self.lang_group = LGI.lang_group_of(self.language)
        self.inventory = std_inventory(self.lang_group)
        # Same names the ph66 phonemizer carries, so either can be handed to old callers.
        self.phonemes_key = self.inventory.phonemes_key
        self.phoneme_groups_key = self.inventory.groups_key
        self.index_to_plabel = self.inventory.id_to_label
        self.index_to_glabel = self.inventory.group_id_to_label
        self.phoneme_id_to_group_id = self.inventory.phoneme_id_to_group_id
        # A missing segmenter package (pythainlp, fugashi, pycantonese) should fail here, once,
        # with its install line - not on the first sentence.
        if _ws.has_segmenter(self.tag):
            _ws.require_segmenter(self.tag)

    # ------------------------------------------------------------------ the G2P model

    @property
    def g2p(self):
        """The loaded G2P, fetched and built on first access."""
        if self._g2p is None:
            self._g2p = self._load_g2p()
        return self._g2p

    def _load_g2p(self):
        from ..standard_g2p import gold_g2p
        model_dir, tokenizer_dir = hub.ensure_g2p_model(self.model_dir, verbose=self.verbose)
        key = (os.path.abspath(model_dir), str(self.device))
        if key not in _G2P_INSTANCES:
            # goldG2P resolves its weights from module globals that point into the CharsiuG2P
            # repository (and fetches them itself when they are missing there); in an
            # installed package they are redirected to the copies `hub` has just made sure of.
            gold_g2p.G2P_MODEL_local_dir = model_dir
            gold_g2p.G2P_TOKENIZER_local_dir = tokenizer_dir
            kwargs = {} if self.cache_size is None else {"cache_size": int(self.cache_size)}
            with _transformers_output(shown=self.verbose >= 2):
                _G2P_INSTANCES[key] = gold_g2p.goldG2P(device=self.device,
                                                       default_lang=self.language, **kwargs)
        return _G2P_INSTANCES[key]

    # ------------------------------------------------------------------ text

    def _split(self, text):
        """
        Text -> a list of items, each a word (str) or None for a silence.

        The text is cut at explicit `<SIL>` tokens, and at pause punctuation when
        `punctuation_sil` is on; each piece is word-segmented by standard_g2p, which is what
        handles the unspaced scripts (th, ja, zh, yue).
        """
        marked = _EXPLICIT_SIL_RE.sub("\x00", text)
        if self.punctuation_sil:
            marked = _PAUSE_RE.sub("\x00", marked)
        items = []
        for piece in marked.split("\x00"):
            items.extend(_ws.segment(piece, self.tag))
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

    def phonemize_sentence(self, text):
        """
        Phonemize one sentence into the language group's local tokens.

        Returns a dict. One entry per TARGET TOKEN, all the same length:
            local_ph   token id in the language group's list (what the aligner decodes)
            gold_phg   phoneme group id (15 groups, shared by every language)
            gold_ph    the same token's id in the 270-token gold inventory
            eipa       the IPA phoneme the G2P wrote, before any backoff
            mipa       the token's own label (differs from eipa where a phoneme backed off)
            tone, stress, length   the phoneme's layers (0 = none / short)
            word_num   index into `words`
        Per sentence:
            words, text, lang, lang_group, phoneme_set
            n_folded       tokens outside the language group's list, now `<unk>`
            gold_unmapped  IPA segments with no gold mapping at all
        """
        items = self._split(text)
        words = [w for w in items if w is not None]
        d = self.g2p.phonemize_words(words, lang=self.language) if words else None
        if d:
            d = _apply_word_phones(d, self.language, items)
        layers = self._expand(d) if d else self._empty_layers()
        return self._assemble(text, items, layers, d.get("gold_unmapped", []) if d else [])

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
                if w is not None and w not in seen:
                    seen.add(w)
                    words.append(w)
        if not words:
            return                              # never load the G2P for nothing
        g2p = self.g2p
        tag = g2p._tag(self.language)
        todo = [w for w in words if (tag, w) not in g2p.cache]
        if g2p.cache_size:
            todo = todo[:g2p.cache_size]
        if todo:
            g2p.ipa_for(todo, lang=self.language)

    def phonemize_ipa(self, ipa):
        """
        Phonemize a transcription that is ALREADY in IPA, without the G2P.

        Read as `ipa_input` describes: words separated by spaces, the phonemes inside a word
        need no separator (`kəmpæɹətɪvli`); spaces between phonemes also work, but then every
        phoneme counts as a word. A tie bar keeps an affricate one phoneme (`t͡ʃ`); without
        one, `tʃ` is two.
        Stress (ˈ ˌ), length (ː ˑ) and tone (tone letters ˥˦˧˨˩, or superscript Chao digits)
        are read off as their layers, exactly as the G2P's own output is. A phoneme
        outside the 270-phoneme gold inventory backs off to its nearest neighbour, or to `<unk>`
        (listed in `gold_unmapped`).

        Returns the same dict as `phonemize_sentence`. The language only picks the language
        group, so for a language BFA has no model for, set the closest one it has.
        """
        from ..standard_g2p import gold_g2p as GG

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
            return self._assemble(ipa, [], self._empty_layers(), [])
        d = {"phonemes": phonemes, "tone": tone, "stress": stress, "length": length,
             "word_num": word_num, "gold_ph": gold_ph, "gold_phg": gold_phg,
             "gold_ph_count": count}
        return self._assemble(ipa, items, self._expand(d), sorted(unmapped))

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
                             segment.get("gold_unmapped", []))
        return out

    # ------------------------------------------------------------------ layers

    def _expand(self, d):
        """standard_g2p's per-phoneme output -> one entry per local token."""
        t = LGI.to_local(d["gold_ph"], self.language, d["gold_ph_count"])
        count = t["local_ph_count"]
        gold_phg = d.get("gold_phg")
        if gold_phg is None or len(gold_phg) != len(d["gold_ph"]):
            gold_phg = [int(PF.GROUPS.get(PI.TOKENS[g], 0)) for g in d["gold_ph"]]
        return {
            "local_ph": [int(i) for i in t["local_ph"]],
            "gold_ph": [int(g) for g in d["gold_ph"]],
            "gold_phg": [int(g) for g in gold_phg],
            "eipa": LGI.expand(d["phonemes"], count),
            "tone": LGI.expand(d["tone"], count),
            "stress": LGI.expand(d["stress"], count),
            "length": LGI.expand(d["length"], count),
            "word_num": LGI.expand(d["word_num"], count),
            "n_folded": int(t["n_folded"]),
        }

    @staticmethod
    def _empty_layers():
        return {"local_ph": [], "gold_ph": [], "gold_phg": [], "eipa": [], "tone": [],
                "stress": [], "length": [], "word_num": [], "n_folded": 0}

    def _assemble(self, text, items, layers, gold_unmapped):
        """
        Lay the tokens out in `items` order, giving each silence a token and a word of its own
        (`<SIL>`, as the ph66 phonemizer does) and renumbering `word_num` to match.
        """
        inv = self.inventory
        keys = ("local_ph", "gold_ph", "gold_phg", "eipa", "tone", "stress", "length")
        by_word = {}
        for pos, wi in enumerate(layers["word_num"]):
            by_word.setdefault(int(wi), []).append(pos)

        out = {k: [] for k in keys}
        out.update(word_num=[], words=[])
        sil = {"local_ph": inv.sil_id, "gold_ph": PI.TOKEN_INDEX[PI.SIL],
               "gold_phg": inv.sil_group, "eipa": PI.SIL, "tone": 0, "stress": 0, "length": 0}
        word_i = 0
        for item in items:
            new_index = len(out["words"])
            if item is None:
                out["words"].append(SIL_WORD)
                for k in keys:
                    out[k].append(sil[k])
                out["word_num"].append(new_index)
                continue
            out["words"].append(item)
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
