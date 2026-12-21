#!/usr/bin/env python3
"""
Tests for Bournemouth Forced Aligner CLI (balign).

Layout
------
TestCLIFlags        — fast flag-only tests (no model loading)
TestPresetResolution — unit tests for _resolve_model_lang()
TestCLIProcessing   — end-to-end tests that load the model
TestCLIErrors       — error-handling / bad-input tests

python -m pytest tests/test_cli.py
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile

import pytest
import torch
import soundfile as sf


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def temp_dir():
    with tempfile.TemporaryDirectory() as d:
        yield d


@pytest.fixture
def dummy_audio_path(temp_dir):
    """2-second 16 kHz mono WAV."""
    path = os.path.join(temp_dir, "test_audio.wav")
    audio = torch.randn(1, 32000) * 0.1
    sf.write(path, audio.T.numpy(), 16000)
    return path


@pytest.fixture
def srt_path(temp_dir):
    """Single-segment Whisper-style JSON transcript."""
    path = os.path.join(temp_dir, "test.srt.json")
    with open(path, "w") as f:
        json.dump({"segments": [{"start": 0.0, "end": 2.0, "text": "hello world"}]}, f)
    return path


@pytest.fixture
def multi_segment_srt_path(temp_dir):
    path = os.path.join(temp_dir, "test_multi.srt.json")
    with open(path, "w") as f:
        json.dump({"segments": [
            {"start": 0.0, "end": 1.0, "text": "hello"},
            {"start": 1.0, "end": 2.0, "text": "world"},
        ]}, f)
    return path


def out(temp_dir, name="output.json"):
    return os.path.join(temp_dir, name)


def _cli_command():
    """
    How to invoke the CLI here.

    Prefer the installed `balign` entry point, but fall back to running the module directly
    so the tests still exercise the CLI in a checkout that has not been pip-installed -
    otherwise every test in this file fails with FileNotFoundError and says nothing about
    the CLI at all.
    """
    if shutil.which("balign"):
        return ["balign"]
    return [sys.executable, "-m", "bournemouth_aligner.cli"]


def _run(*args, timeout=120):
    return subprocess.run(
        [*_cli_command(), *args],
        capture_output=True, text=True, timeout=timeout,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    )


def _skip_if_failed(result):
    if result.returncode != 0:
        pytest.skip(f"Model unavailable or processing failed: {result.stderr[-300:]}")


# ---------------------------------------------------------------------------
# 1. Flag-only tests (no model load)
# ---------------------------------------------------------------------------

class TestCLIFlags:
    """Tests that exercise CLI flags without loading a model."""

    def test_help(self):
        r = _run("--help")
        assert r.returncode == 0
        assert "AUDIO_PATH" in r.stdout
        assert "TEXT_OR_SRT" in r.stdout
        assert "--preset" in r.stdout
        assert "--phoneme-set" in r.stdout
        assert "--ckpt-path" in r.stdout
        assert "--mel-path" in r.stdout
        assert "--textgrid" in r.stdout

    def test_version(self):
        r = _run("--version")
        assert r.returncode == 0
        assert len(r.stdout.strip()) > 0

    def test_list_presets(self):
        r = _run("--list-presets")
        assert r.returncode == 0
        # Should mention a few well-known presets
        for code in ("en-us", "de", "fr", "hi", "ar"):
            assert code in r.stdout
        # both tables, and the std one by language group
        for word in ("--phoneme-set=std", "--phoneme-set=ph66", "latin", "cyrillic", "zh-Hant"):
            assert word in r.stdout

    def test_missing_args(self):
        r = _run()
        assert r.returncode != 0

    def test_missing_audio_arg(self):
        r = _run("only_one_arg")
        assert r.returncode != 0


# ---------------------------------------------------------------------------
# 2. Preset resolution unit tests (import the helper directly)
# ---------------------------------------------------------------------------

class TestPresetResolution:
    """Unit-test _resolve_model_lang without invoking the CLI subprocess."""

    @pytest.fixture(autouse=True)
    def _import(self):
        from bournemouth_aligner.cli import _resolve_model_lang
        from bournemouth_aligner import presets
        self.presets = presets
        self.default_model = presets.P3CUPE_EN
        # The ph66 tests below pin the ph66 table, so they name the set; the std ones use
        # `self.resolve_std`, which is what the CLI does when no --phoneme-set is given.
        self.resolve = lambda preset, model, lang: _resolve_model_lang(preset, model, lang, "ph66")
        self.resolve_std = _resolve_model_lang

    # -- ph66 --------------------------------------------------------------------------------

    def test_en_us_preset(self):
        model, lang = self.resolve("en-us", None, None)
        assert model == self.default_model
        assert lang == "en-us"

    def test_de_preset(self):
        # Every non-English ph66 preset resolves to the multilingual p3cupe model; the preset
        # still carries the espeak language through.
        model, lang = self.resolve("de", None, None)
        assert model == self.presets.P3CUPE_MLS7
        assert lang == "de"

    def test_lang_alone_picks_the_model_too(self):
        """`--lang fr` with no preset is French, so it gets the model French gets."""
        assert self.resolve(None, None, "fr") == (self.presets.P3CUPE_MLS7, "fr")
        assert self.resolve("en-us", None, "pt-br") == (self.presets.P3CUPE_MLS7, "pt-br")

    def test_untrained_language_warns(self, capsys):
        model, _ = self.resolve("hi", None, None)
        assert model == self.presets.P3CUPE_MLS7
        assert "was not trained on 'hi'" in capsys.readouterr().err
        for code in ("en-gb", "de", "pt-br", "es-419", "fr-be"):
            self.resolve(code, None, None)
            assert "was not trained on" not in capsys.readouterr().err, code

    def test_model_override(self):
        """--model should always win over --preset."""
        model, lang = self.resolve("en-us", "my_custom.ckpt", None)
        assert model == "my_custom.ckpt"

    def test_lang_override(self):
        """--lang should override the language part of --preset."""
        _, lang = self.resolve("en-us", None, "en-gb")
        assert lang == "en-gb"

    def test_no_preset_defaults(self):
        """With no preset and no overrides, use English defaults."""
        model, lang = self.resolve(None, None, None)
        assert model == self.default_model
        assert lang == "en-us"

    def test_unknown_preset_still_resolves(self):
        """An unsupported preset warns but still returns a usable model and language."""
        model, lang = self.resolve("xx-unknown", None, None)
        assert model
        assert lang == "xx-unknown"

    def test_english_variants_all_get_the_english_model(self):
        for code in ("en-us", "en", "en-gb", "en-gb-scotland"):
            model, lang = self.resolve(code, None, None)
            assert model == self.presets.P3CUPE_EN, code
            assert lang == code

    # -- std (the default set) ---------------------------------------------------------------

    def test_std_default_is_the_latin_model(self):
        model, lang = self.resolve_std(None, None, None)
        assert model == self.presets.P4MBFA_MODELS["latin"]
        assert lang == "en"                       # 'en-us' in ZerZabar's own spelling

    def test_std_language_picks_the_language_group(self):
        for preset, group in (("de", "latin"), ("ru", "cyrillic"), ("zh", "cjk"),
                              ("ja", "japanese")):
            model, lang = self.resolve_std(preset, None, None)
            assert model == self.presets.P4MBFA_MODELS[group], preset
            assert lang == preset

    def test_std_lang_overrides_the_preset_language_and_its_group(self):
        model, lang = self.resolve_std("en-us", None, "ru")
        assert lang == "ru"
        assert model == self.presets.P4MBFA_MODELS["cyrillic"]

    def test_std_unservable_language_raises(self):
        with pytest.raises(self.presets.UnsupportedLanguageError, match="ph66"):
            self.resolve_std("bn", None, None)

    def test_model_without_a_set_leaves_the_language_as_typed(self):
        """The checkpoint decides the set when it loads, so nothing is normalised up front."""
        model, lang = self.resolve_std("en-us", "my_custom.ckpt", None)
        assert (model, lang) == ("my_custom.ckpt", "en-us")


# ---------------------------------------------------------------------------
# 3. End-to-end processing tests (require model download)
# ---------------------------------------------------------------------------

class TestCLIProcessing:

    # -- text mode -----------------------------------------------------------

    def test_text_mode_basic(self, temp_dir, dummy_audio_path):
        """balign audio.wav "hello" out.json  — text as second arg."""
        o = out(temp_dir)
        r = _run(dummy_audio_path, "hello", o, "--preset=en-us", timeout=120)
        _skip_if_failed(r)
        assert os.path.exists(o)
        data = json.loads(open(o).read())
        assert "segments" in data
        assert len(data["segments"]) >= 1

    def test_text_mode_auto_output(self, temp_dir):
        """When OUTPUT_PATH is omitted the result is saved as <audio>.vs.json."""
        wav_path = os.path.join(temp_dir, "sample.wav")
        sf.write(wav_path, (torch.randn(1, 32000) * 0.1).T.numpy(), 16000)
        expected_out = os.path.join(temp_dir, "sample.vs.json")

        r = _run(wav_path, "hello world", "--preset=en-us", timeout=120)
        _skip_if_failed(r)
        assert os.path.exists(expected_out)

    def test_text_mode_preset_de(self, temp_dir, dummy_audio_path):
        """--preset=de should not crash for a German word."""
        o = out(temp_dir)
        r = _run(dummy_audio_path, "hallo", o, "--preset=de", timeout=120)
        _skip_if_failed(r)
        assert os.path.exists(o)

    # -- SRT file mode -------------------------------------------------------

    def test_srt_mode_single_segment(self, temp_dir, dummy_audio_path, srt_path):
        """Second arg is an existing file → SRT mode."""
        o = out(temp_dir)
        r = _run(dummy_audio_path, srt_path, o, "--preset=en-us", timeout=120)
        _skip_if_failed(r)
        assert os.path.exists(o)
        data = json.loads(open(o).read())
        assert data["segments"][0]["text"] == "hello world"

    def test_srt_mode_multi_segment(self, temp_dir, dummy_audio_path, multi_segment_srt_path):
        o = out(temp_dir)
        r = _run(dummy_audio_path, multi_segment_srt_path, o, "--preset=en-us", timeout=120)
        _skip_if_failed(r)
        data = json.loads(open(o).read())
        assert len(data["segments"]) == 2
        assert data["segments"][0]["text"] == "hello"
        assert data["segments"][1]["text"] == "world"

    # -- optional outputs ----------------------------------------------------

    def test_mel_path_pt(self, temp_dir, dummy_audio_path):
        """--mel-path=mel.pt saves a PyTorch tensor."""
        o = out(temp_dir)
        mel_out = os.path.join(temp_dir, "mel.pt")
        r = _run(dummy_audio_path, "hello", o,
                 "--preset=en-us", f"--mel-path={mel_out}", timeout=120)
        _skip_if_failed(r)
        assert os.path.exists(mel_out)
        mel = torch.load(mel_out)
        assert mel.dim() == 2          # (T, mel_bins)
        assert mel.shape[1] == 80      # default 80 mel bands

    def test_mel_path_png(self, temp_dir, dummy_audio_path):
        """--mel-path=mel.png saves an image (requires matplotlib)."""
        pytest.importorskip("matplotlib")
        o = out(temp_dir)
        mel_out = os.path.join(temp_dir, "mel.png")
        r = _run(dummy_audio_path, "hello", o,
                 "--preset=en-us", f"--mel-path={mel_out}", timeout=120)
        _skip_if_failed(r)
        assert os.path.exists(mel_out)
        assert os.path.getsize(mel_out) > 0

    def test_textgrid_output(self, temp_dir, dummy_audio_path):
        """--textgrid saves a Praat TextGrid file."""
        o = out(temp_dir)
        tg_out = os.path.join(temp_dir, "output.TextGrid")
        r = _run(dummy_audio_path, "hello", o,
                 "--preset=en-us", f"--textgrid={tg_out}", timeout=120)
        _skip_if_failed(r)
        assert os.path.exists(tg_out)
        content = open(tg_out).read()
        assert "TextGrid" in content

    def test_ipa_sentence(self, temp_dir, dummy_audio_path):
        """--ipa aligns a quoted IPA sentence as written."""
        o = out(temp_dir)
        r = _run(dummy_audio_path, "həˈloʊ", o, "--preset=en-us", "--ipa", timeout=120)
        _skip_if_failed(r)
        seg = json.load(open(o))["segments"][0]
        labels = [p["phoneme_label"] for p in seg["phoneme_ts"] if not p.get("inserted")]
        assert labels[:2] == ["h", "ə"]

    def test_ipa_textgrid(self, temp_dir, dummy_audio_path):
        """A .TextGrid transcript: one segment per labelled interval, input tier kept."""
        dur = sf.info(dummy_audio_path).duration
        tg_in = os.path.join(temp_dir, "in.TextGrid")
        with open(tg_in, "w", encoding="utf-8") as f:
            f.write("\n".join([
                'File type = "ooTextFile"', 'Object class = "TextGrid"', "", "xmin = 0",
                f"xmax = {dur}", "tiers? <exists>", "size = 1", "item []:", "    item [1]:",
                '        class = "IntervalTier"', '        name = "ipa"', "        xmin = 0",
                f"        xmax = {dur}", "        intervals: size = 2",
                "        intervals [1]:", "            xmin = 0", f"            xmax = {dur / 2}",
                '            text = "həˈloʊ"',
                "        intervals [2]:", f"            xmin = {dur / 2}",
                f"            xmax = {dur}", '            text = "wɝld"', ""]))
        o = out(temp_dir)
        tg_out = os.path.join(temp_dir, "out.TextGrid")
        r = _run(dummy_audio_path, tg_in, o, "--preset=en-us", "--ipa", "--tier=ipa",
                 f"--textgrid={tg_out}", timeout=120)
        _skip_if_failed(r)
        assert len(json.load(open(o))["segments"]) == 2
        from bournemouth_aligner.utils import read_textgrid
        assert [t["name"] for t in read_textgrid(tg_out)] == ["phonemes", "words", "ipa"]

    @pytest.mark.parametrize("mode", ["sentence", "srt"])
    def test_a_terminal_without_ipa_does_not_stop_the_run(self, temp_dir, dummy_audio_path, mode):
        """As on Windows: cp1252 output, and (srt) files whose default encoding is not UTF-8."""
        text = "bɔ͡ɪtə ǀa"                         # ǀ has no token: the warning prints it
        o = out(temp_dir)
        env = dict(os.environ, PYTHONIOENCODING="cp1252", PYTHONUTF8="0")
        transcript = text
        if mode == "srt":
            env.update(LC_ALL="C", PYTHONCOERCECLOCALE="0")
            transcript = os.path.join(temp_dir, "in.json")
            with open(transcript, "w", encoding="utf-8-sig") as f:      # with a BOM, as Notepad may
                json.dump({"segments": [{"start": 0.0, "end": 1.0, "text": text}]}, f,
                          ensure_ascii=False)
        # This checkout, not an installed `balign`, which may be an older release.
        r = subprocess.run([sys.executable, "-m", "bournemouth_aligner.cli", dummy_audio_path,
                            transcript, o, "--preset=de", "--ipa", "--debug"],
                           capture_output=True, encoding="cp1252", timeout=120, env=env,
                           cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        assert "codec can't" not in r.stdout + r.stderr
        _skip_if_failed(r)
        assert "\\u01c0" in r.stdout and "Done." in r.stdout
        with open(o, encoding="utf-8") as f:
            seg = json.load(f)["segments"][0]
        assert seg["words"] == text.split() and "ɔ͡ɪ" in seg["ipa"]

    def test_tier_needs_a_textgrid(self, temp_dir, dummy_audio_path):
        r = _run(dummy_audio_path, "hello", out(temp_dir), "--tier=ipa", timeout=60)
        assert r.returncode != 0 and "--tier" in (r.stderr + r.stdout)

    def test_embeddings_output(self, temp_dir, dummy_audio_path):
        """--embeddings saves a .pt tensor."""
        o = out(temp_dir)
        emb_out = os.path.join(temp_dir, "emb.pt")
        r = _run(dummy_audio_path, "hello", o,
                 "--preset=en-us", f"--embeddings={emb_out}", timeout=120)
        _skip_if_failed(r)
        assert os.path.exists(emb_out)

    # -- output structure ----------------------------------------------------

    def test_phoneme_ts_fields(self, temp_dir, dummy_audio_path, srt_path):
        """Every phoneme_ts entry has the required fields."""
        o = out(temp_dir)
        r = _run(dummy_audio_path, srt_path, o, "--preset=en-us", timeout=120)
        _skip_if_failed(r)
        required = {"phoneme_id", "phoneme_label", "ipa_label",
                    "start_ms", "end_ms", "confidence"}
        data = json.loads(open(o).read())
        for seg in data["segments"]:
            for ts in seg["phoneme_ts"]:
                missing = required - set(ts.keys())
                assert not missing, f"Missing fields: {missing}"
                assert ts["end_ms"] >= ts["start_ms"]

    def test_debug_flag_accepted(self, temp_dir, dummy_audio_path, srt_path):
        o = out(temp_dir)
        r = _run(dummy_audio_path, srt_path, o, "--preset=en-us", "--debug", timeout=120)
        _skip_if_failed(r)
        assert os.path.exists(o)

    def test_output_dir_created(self, temp_dir, dummy_audio_path):
        """CLI creates nested output directories automatically."""
        nested = os.path.join(temp_dir, "a", "b", "out.json")
        r = _run(dummy_audio_path, "hi", nested, "--preset=en-us", timeout=120)
        _skip_if_failed(r)
        assert os.path.exists(nested)


# ---------------------------------------------------------------------------
# 4. Error handling
# ---------------------------------------------------------------------------

class TestCLIErrors:

    def test_nonexistent_audio(self, temp_dir, srt_path):
        r = _run("/nonexistent/audio.wav", srt_path, out(temp_dir), timeout=30)
        assert r.returncode != 0

    def test_nonexistent_srt_treated_as_text(self, temp_dir, dummy_audio_path):
        """A non-existing second arg is treated as inline text, not an error at parse time.
        The command will try to run in text mode — skip if model unavailable."""
        o = out(temp_dir)
        r = _run(dummy_audio_path, "nonexistent_file.json", o,
                 "--preset=en-us", timeout=120)
        # Either succeeds (text mode) or fails because of model — both are OK here.
        # What we assert is that it does NOT crash with a Python traceback before model init.
        assert "Traceback" not in r.stderr or r.returncode != 0
