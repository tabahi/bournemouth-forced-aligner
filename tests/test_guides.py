"""
The web interface's phoneme and tone guides (web_interface/static/guides) are a copy that ZerZabar's
`scripts/build_phoneme_guides.py --json` writes. These tests fail when the copy no longer matches the
installed ZerZabar: run that script again.
"""
import json
from pathlib import Path

import pytest

from bournemouth_aligner.g2p import ipa, tokens_of
from bournemouth_aligner.presets import P4MBFA_MODELS

GUIDES = Path(__file__).resolve().parent.parent / "web_interface" / "static" / "guides"
GROUPS = sorted(g for g in P4MBFA_MODELS if g != "fallback")


def load(name):
    return json.loads((GUIDES / f"{name}.json").read_text(encoding="utf-8"))


def test_index_lists_every_group_with_a_model():
    assert load("index") == {"phonemes": GROUPS, "tones": True}


@pytest.mark.parametrize("group", GROUPS)
def test_guide_describes_exactly_the_tokens_of_the_group(group):
    guide = load(f"phonemes-{group}")
    assert guide["model"] == P4MBFA_MODELS[group]
    assert set(guide["tokens"]) == set(tokens_of(group)) - {"<blank>"}
    assert all(t["name"] and t["plain"] for t in guide["tokens"].values())


def test_tone_guide_has_the_tone_numbers_of_the_g2p():
    assert load("tones")["vocab"] == list(ipa.TONE_VOCAB)
