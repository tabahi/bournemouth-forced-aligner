"""
The ph66 phoneme set: espeak-ng IPA reduced to 66 phonemes and 16 groups.

The phonemizer itself is `ipamappers/ph66_phonemeizer.py`, unchanged. This module only builds
it and describes its label space, and is where the optional dependency is reported: ph66 needs
the `phonemizer` package and a system espeak-ng, which the default (std) phoneme set does not.
"""

from .base import Inventory


def ph66_inventory(phonemizer):
    """The ph66 label space, read off a `ph66_phonemeizer.Phonemizer`."""
    label_to_id = {label: idx for idx, label in phonemizer.index_to_plabel.items()}
    group_label_to_id = {label: idx for idx, label in phonemizer.index_to_glabel.items()}
    # 'noise' is the last id in both spaces. p3cupe has no blank class and never makes it a
    # target, so it exists only as the padding filler for ragged batches and as the slot the
    # classifier keeps for downstream tooling that indexes by it.
    return Inventory(
        name="ph66", phoneme_set="ph66",
        id_to_label=dict(phonemizer.index_to_plabel),
        group_id_to_label=dict(phonemizer.index_to_glabel),
        phoneme_id_to_group_id=dict(phonemizer.phoneme_id_to_group_id),
        sil_id=label_to_id['SIL'], sil_group=group_label_to_id['SIL'],
        pad_id=label_to_id['noise'], pad_group=group_label_to_id['noise'],
        phonemes_key=phonemizer.phonemes_key, groups_key=phonemizer.phoneme_groups_key)


def make_ph66_phonemizer(language, verbose=1):
    """A ph66 phonemizer for an espeak-ng language code, with `.inventory` attached."""
    try:
        from ..ipamappers.ph66_phonemeizer import Phonemizer
    except ImportError as e:
        raise ImportError(
            "phoneme_set='ph66' needs the `phonemizer` package and espeak-ng:\n"
            "    pip install 'bournemouth-forced-aligner[ph66]'\n"
            "    apt-get install espeak-ng        (or the equivalent for your system)\n"
            f"({e})") from e
    phonemizer = Phonemizer(language=language, remove_noise_phonemes=True, verbose=verbose)
    phonemizer.inventory = ph66_inventory(phonemizer)
    return phonemizer


_PH66_DIPHTHONGS = ("aɪ", "eɪ", "aʊ", "oʊ", "ɔɪ")
_TIES = ("͡", "͜")


def _untie(phone):
    for tie in _TIES:
        phone = phone.replace(tie, "")
    return phone


def ph66_phonemize_ipa(phonemizer, ipa):
    """
    An IPA transcription -> the dict `phonemize_sentence` returns, in ph66 labels, without
    espeak-ng.

    The transcription is read as `ipa_input` describes. Each phone goes through the same mapper
    as espeak-ng's output: `t͡ʃ` -> `tʃ`, `aː` -> `a:`, `ʈ͡ʂʰ` -> `t ʃ`, `ɬ` -> `l`. Two
    vowels make one ph66 diphthong when tied (`a͡ɪ`) or written as one of its five off-glide
    diphthongs (`aɪ eɪ aʊ oʊ ɔɪ`); `ai` stays two vowels, as hiatus. ph66 has no stress or
    tone, so those marks are dropped. A phone the mapper cannot place is left out (like
    espeak-ng's noise phones) and listed in `unmapped`.
    """
    from ..ipamappers.ph66_mapper import (get_compound_phoneme_mapping, phoneme_groups_mapper,
                                          phoneme_mapped_index)
    from ..standard_g2p.gold_g2p import segment_ipa
    from .ipa_input import split_ipa

    ph_key, grp_key = phonemizer.phonemes_key, phonemizer.phoneme_groups_key
    out = {ph_key: [], grp_key: [], "eipa": [], "mipa": [], "word_num": [], "words": [],
           "text": ipa}
    unmapped = set()
    for item in split_ipa(ipa):
        word_idx = len(out["words"])
        if item is None:
            sil = phoneme_mapped_index["SIL"]
            out[ph_key].append(sil)
            out[grp_key].append(phoneme_groups_mapper[sil])
            out["eipa"].append("SIL")
            out["mipa"].append("SIL")
            out["word_num"].append(word_idx)
            out["words"].append("<sil>")
            continue
        phones = segment_ipa(item, keep_length=True)
        merged, i = [], 0
        while i < len(phones):
            pair = phones[i] + phones[i + 1] if i + 1 < len(phones) else ""
            if pair and pair in _PH66_DIPHTHONGS:
                merged.append(pair)
                i += 2
            else:
                merged.append(phones[i])
                i += 1
        n_before = len(out[ph_key])
        for phone in merged:
            labels = get_compound_phoneme_mapping(_untie(phone))
            if not labels or any(lab not in phoneme_mapped_index or lab == "noise"
                                 for lab in labels):
                unmapped.add(phone)
                continue
            for k, lab in enumerate(labels):
                idx = phoneme_mapped_index[lab]
                out[ph_key].append(idx)
                out[grp_key].append(phoneme_groups_mapper[idx])
                out["mipa"].append(lab)
                out["eipa"].append(phone if k == 0 else "-")
                out["word_num"].append(word_idx)
        if len(out[ph_key]) > n_before:
            out["words"].append(item)
    # a word that lost every phone leaves its neighbouring pauses side by side: keep one
    keep = [i for i, m in enumerate(out["mipa"])
            if not (m == "SIL" and (i == 0 or out["mipa"][i - 1] == "SIL"
                                    or i == len(out["mipa"]) - 1))]
    if len(keep) != len(out["mipa"]):
        for key in (ph_key, grp_key, "eipa", "mipa", "word_num"):
            out[key] = [out[key][i] for i in keep]
        used = sorted(set(out["word_num"]))
        remap = {old: new for new, old in enumerate(used)}
        out["words"] = [w for i, w in enumerate(out["words"]) if i in remap]
        out["word_num"] = [remap[w] for w in out["word_num"]]
    out["unmapped"] = sorted(unmapped)
    return out
