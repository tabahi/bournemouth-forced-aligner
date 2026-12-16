"""
Transcriptions that are already IPA: how both phoneme sets read them.

    "ˈmamə | ˈmɨla ˈramu"  ->  ["ˈmamə", None, "ˈmɨla", "ˈramu"]     (None: a pause)

Words are separated by whitespace, and the phonemes inside a word need no separator: the
standard_g2p IPA segmenter splits them (`gold_g2p.segment_ipa` / `decompose_ipa`), so a tie bar
keeps an affricate whole (`t͡ʃ`) and `tʃ` is two phonemes. `|` and `‖` (the IPA minor and major
group marks) and an explicit `<SIL>` are pauses; `, ; ? … — –` are pauses too when punctuation
silences are on, and are dropped when they are off. `.` is a syllable break, not a pause, and
`!` is not one either (it is typed for the click ǃ).
"""

import re

SIL_WORD = "<SIL>"

_PAUSE_RE = re.compile(re.escape(SIL_WORD) + r"|[|‖]+")
_PUNCT_RE = re.compile(r"[,;?…—–]+")


def split_ipa(ipa, punctuation_sil=True):
    """An IPA transcription -> a list of words (str) and pauses (None), no pause at either end
    and never two in a row."""
    marked = _PAUSE_RE.sub("\x00", ipa or "")
    marked = _PUNCT_RE.sub("\x00" if punctuation_sil else " ", marked)
    items = []
    for piece in marked.split("\x00"):
        items.extend(piece.split())
        items.append(None)
    return tidy_pauses(items)


def tidy_pauses(items):
    """Drop pauses (None) at either end of `items` and all but one of any run of them."""
    out = []
    for item in items:
        if item is None and (not out or out[-1] is None):
            continue
        out.append(item)
    while out and out[-1] is None:
        out.pop()
    return out
