import click
import json
import os
import sys
import textwrap
from .core import BFA
from .presets import (DEFAULT_LANG, DEFAULT_PHONEME_SET, MLS7_LANGS, P3CUPE_EN, P3CUPE_MLS7,
                      LANGUAGE_MODELS, P4MBFA_MODELS, PHONEME_SETS, get_preset, get_std_preset,
                      std_languages)

from . import __version__

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve_model_lang(preset, model, lang, phoneme_set=None):
    """
    Return (model_name, language) after applying preset then any explicit overrides.

    `phoneme_set` None means the default set - unless `model` is given, in which case the
    checkpoint decides the set when it is loaded and the language is passed through as typed.
    """
    if phoneme_set == "ph66":
        # The language picks the model (English, or English + 7), whichever option named it.
        language = lang or preset or DEFAULT_LANG
        if model:
            return model, language
        preset_model, language, note = get_preset(language, lang=language)
        if note:
            click.echo(f"Warning: {note}", err=True)
        return preset_model, language

    language = lang or preset or DEFAULT_LANG
    if model and phoneme_set is None:
        return model, language
    # Raises, with the way out in the message, for a language the std set cannot serve.
    preset_model, code, _group, _note = get_std_preset(language)
    return model or preset_model, code



# ---------------------------------------------------------------------------
# CLI command
# ---------------------------------------------------------------------------

class _Command(click.Command):
    """The command, with output that cannot fail on a character the terminal has no code for
    (IPA on a Windows code page such as cp1252): it is printed as an escape, `\\u0254`."""

    def main(self, *args, **kwargs):
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(errors="backslashreplace")
        return super().main(*args, **kwargs)


@click.command(cls=_Command)
@click.argument('audio_path', required=False, default=None)
@click.argument('text_or_srt', required=False, default=None)
@click.argument('output_path', required=False, default=None)
# ---- preset / model / language ----
@click.option('--preset', default=None, metavar='LANG',
              help='Language preset, e.g. en-us, de, fr, hi. '
                   'Automatically picks the right model and language code. '
                   'Run `balign --list-presets` to see all options.')
@click.option('--phoneme-set', type=click.Choice(PHONEME_SETS), default=None,
              help=f'Phoneme set and, with it, the model family: "std" (ZerZabar '
                   f'phonemes, p4mbfa models) or "ph66" (espeak-ng, p3cupe models). '
                   f'Default: {DEFAULT_PHONEME_SET}, or whatever --model / --ckpt-path is.')
@click.option('--model', default=None,
              help='Published model to use instead of the preset\'s (advanced): mbfa-latin, '
                   'mbfa-latin-benchmark, mbfa-latin-noEnglish, mbfa-cyrillic, mbfa-cjk, '
                   'mbfa-japanese, mbfa-vietnamese, mbfa-thai, mbfa-abjad, mbfa-brahmic, '
                   'mbfa-other-alphabetic, mbfa-english, mbfa-urdu, mbfa-fallback, CUPE-3-en, '
                   'CUPE-3-en-base, CUPE-3-mls7, or a Hugging Face repository id. Downloaded '
                   'on first use.')
@click.option('--ckpt-path', type=click.Path(), default=None,
              help='Path to a model on disk (advanced): a release directory (config.json + '
                   'model.safetensors) or a training checkpoint file, of either family. '
                   'Overrides --model and decides the phoneme set by itself.')
@click.option('--lang', default=None,
              help='Language code, e.g. en-us, de, fr, ru, zh (espeak-ng codes with '
                   '--phoneme-set=ph66), or "rare" for a language without one: mbfa-fallback '
                   'aligns it, or the model given with --model. Overrides the language part of --preset.')
@click.option('--g2p-device', default=None,
              help='Device for the std set\'s G2P model. Default: same as --device.')
@click.option('--g2p-revision', default=None, metavar='REV',
              help='std set: branch, tag or commit of the G2P models on the Hugging Face Hub '
                   '(a tag or commit for fixed models). Default: the newest.')
@click.option('--pins', type=click.Path(exists=True, dir_okay=False), default=None,
              help='std set: a file of your own pronunciations, used before anything else. '
                   'Tab-separated: language, word, IPA; # starts a comment.')
@click.option('--dictionary/--no-dictionary', default=True,
              help='std set: look words up in the pronunciation dictionary first (default), '
                   'or let the neural G2P model read every word.')
@click.option('--g2p-rules/--no-g2p-rules', default=True,
              help='std set: read acronyms, possessives and hyphenated words by rule '
                   '(default).')
@click.option('--choose-readings/--first-reading', default=True,
              help='std set: where a word has several readings (a heteronym: "the record", '
                   '"to record"), align each and keep the one the audio fits best (default), '
                   'or take the G2P\'s first reading.')
@click.option('--ipa', is_flag=True, default=False,
              help='The transcript is already in IPA: align it as written, without the G2P '
                   'or espeak-ng. Words are separated by spaces, | and ‖ mark pauses. In the '
                   'std set --lang then only picks the model: for a language BFA has no code '
                   'for, give --lang=rare; --model then names another model than mbfa-fallback.')
@click.option('--tier', default=None, metavar='NAME',
              help='TextGrid input: the tier to align, by name or 1-based number. '
                   'Default: the first interval tier with any text.')
@click.option('--punctuation-sil/--no-punctuation-sil', default=True,
              help='std set only: write a silence at pause punctuation, as ph66 always '
                   'does, so a pause has somewhere to go. On by default; the aligner skips '
                   'a silence the speaker did not make.')
# ---- output options ----
@click.option('--embeddings', type=click.Path(), default=None,
              help='Save per-phoneme embeddings to this .pt file.')
@click.option('--mel-path', type=click.Path(), default=None,
              help='Save mel spectrogram to this file. '
                   'Use .png for an image or .pt for a raw tensor.')
@click.option('--textgrid', type=click.Path(), default=None,
              help='Save a Praat TextGrid to this file.')
# ---- tuning ----
@click.option('--device', default='auto', show_default=True,
              help='Inference device: cpu, cuda, or auto.')
@click.option('--duration-max', default=60.0, type=float, show_default=True,
              help='Padded segment duration in seconds (for windowed processing) for batching many segments. Only effective when the segment is shorter than this value. Keep it slighly above the mean expected duration (10s to 60s based on available memory). This will not trim a longer segment. The longer than this segments are processed separately on their own without a batch. ')
@click.option('--boundary-bonus-weight', default=None, type=float,
              help='Weight on the log-mel acoustic-change bonus added to every phone-onset '
                   'transition. Default: 15. 0 '
                   'turns it off; see the constructor docstring for what it is measured to '
                   'cost and buy.')
@click.option('--boundary-contrast-frames', default=None, type=int,
              help='Moving-average window, in 5 ms frames, that the onset bonus measures '
                   'acoustic change against. Default: the phoneme set\'s (33).')
@click.option('--sub-frame-onsets/--frame-grid-onsets', default=True,
              help='Place onsets at the interpolated crossing of two posteriors (default) '
                   'rather than on the 5 ms frame grid.')
@click.option('--min-phone-frames', default=None, type=int,
              help='Shortest phone the aligner may produce, in 5 ms frames. Default: the '
                   "checkpoint's own training value.")
# ---- VAD ----
@click.option('--no-vad', is_flag=True, default=False,
              help='Do not use the VAD (a small model that tells speech from silence, breath '
                   'and other noise). By default it keeps phones off non-speech and extends '
                   'phone ends over trailing speech.')
@click.option('--vad-breath', is_flag=True, default=False,
              help='Also label the stretches of a pause the VAD calls breath as `breath` '
                   'entries.')
# ---- misc ----
@click.option('--debug/--no-debug', default=False,
              help='Print detailed progress information.')
@click.option('--list-presets', is_flag=True, default=False,
              help='Print all supported language presets and exit.')
# ---- web interface ----
@click.option('--web', is_flag=True, default=False,
              help='Start the local web interface instead of aligning a file: align, '
                   'transcribe (Whisper) and hand-correct timestamps in the browser. '
                   'Needs `pip install "bournemouth-forced-aligner[web]"`.')
@click.option('--host', default='127.0.0.1', show_default=True,
              help='--web: address to listen on. Keep the default unless you mean to share '
                   'the server on your network.')
@click.option('--port', default=7860, show_default=True, type=int,
              help='--web: port to listen on.')
@click.option('--no-browser', is_flag=True, default=False,
              help='--web: do not open a browser tab.')
@click.version_option(__version__, '--version', '-v', message='%(version)s')
def main(audio_path, text_or_srt, output_path,
         preset, phoneme_set, model, ckpt_path, lang, g2p_device, g2p_revision, pins,
         dictionary, g2p_rules, choose_readings, ipa, tier, punctuation_sil,
         embeddings, mel_path, textgrid,
         device, duration_max, boundary_bonus_weight, boundary_contrast_frames,
         sub_frame_onsets, min_phone_frames, no_vad, vad_breath,
         debug, list_presets, web, host, port, no_browser):
    """Bournemouth Forced Aligner — extract phoneme timestamps from audio.

    \b
    TEXT mode (default):
        balign butterfly.wav "butterfly" --preset=en-us
        balign speech.wav "hello world" output.json --preset=en-us --mel-path=mel.png

    \b
    SRT/transcript file mode (auto-detected when TEXT_OR_SRT is an existing file):
        balign audio.wav transcript.srt.json output.json --preset=en-us

    \b
    TextGrid mode (TEXT_OR_SRT is a .TextGrid; each labelled interval is one segment):
        balign audio.wav sentences.TextGrid --tier=ipa --ipa --lang=ru --textgrid=out.TextGrid

    \b
    WEB interface (local server, opens in the browser):
        balign --web

    \b
    When OUTPUT_PATH is omitted the result is saved next to the audio file,
    e.g. butterfly.wav → butterfly.vs.json
    """

    if list_presets:
        click.echo(_preset_help())
        return

    if web:
        from .web_interface.server import run as run_web
        run_web(host=host, port=port, open_browser=not no_browser,
                device=device if device else "auto")
        return

    # ------------------------------------------------------------------
    # Validate required positional arguments
    # ------------------------------------------------------------------
    if not audio_path or not text_or_srt:
        raise click.UsageError(
            "Missing arguments: AUDIO_PATH and TEXT_OR_SRT are required.\n"
            "Usage: balign AUDIO_PATH TEXT_OR_SRT [OUTPUT_PATH] [OPTIONS]\n"
            "  Run 'balign --help' for full usage.\n"
            "  Run 'balign --list-presets' for supported language codes."
        )
    if not os.path.exists(audio_path):
        raise click.BadParameter(f"File not found: {audio_path}", param_hint="AUDIO_PATH")

    # ------------------------------------------------------------------
    # Resolve output path
    # ------------------------------------------------------------------
    if output_path is None:
        base = os.path.splitext(os.path.abspath(audio_path))[0]
        output_path = base + ".vs.json"

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    # ------------------------------------------------------------------
    # Decide: text mode vs SRT mode
    # ------------------------------------------------------------------
    srt_mode = os.path.isfile(text_or_srt)
    textgrid_mode = srt_mode and text_or_srt.lower().endswith(".textgrid")
    if tier is not None and not textgrid_mode:
        raise click.UsageError("--tier is for a TextGrid transcript (a .TextGrid file)")
    if srt_mode:
        srt_path = text_or_srt
        input_text = None
    else:
        srt_path = None
        input_text = text_or_srt

    # ------------------------------------------------------------------
    # Resolve model + language
    # ------------------------------------------------------------------
    if ckpt_path:
        # The path decides the model and the phoneme set; only the language is left to say.
        resolved_model, resolved_lang = None, lang or preset or DEFAULT_LANG
    else:
        try:
            resolved_model, resolved_lang = _resolve_model_lang(
                preset or (None if lang else DEFAULT_LANG), model, lang, phoneme_set)
        except ValueError as exc:
            raise click.UsageError(str(exc))

    # ------------------------------------------------------------------
    # Debug header
    # ------------------------------------------------------------------
    if debug:
        click.echo("Bournemouth Forced Aligner")
        click.echo(f"  Audio    : {audio_path}")
        kind = "[TextGrid] " if textgrid_mode else "[SRT] "
        click.echo(f"  Input    : {kind + srt_path if srt_mode else '[text] ' + repr(input_text)}"
                   f"{' (IPA)' if ipa else ''}")
        click.echo(f"  Output   : {output_path}")
        click.echo(f"  Model    : {ckpt_path or resolved_model}")
        shown_set = phoneme_set or ("from the model" if (ckpt_path or model)
                                    else DEFAULT_PHONEME_SET)
        click.echo(f"  Phonemes : {shown_set}")
        click.echo(f"  Language : {resolved_lang}")
        click.echo(f"  Device   : {device}")
        if mel_path:
            click.echo(f"  Mel path : {mel_path}")
        if textgrid:
            click.echo(f"  TextGrid : {textgrid}")
        if embeddings:
            click.echo(f"  Embeddings: {embeddings}")
        click.echo("-" * 52)

    # ------------------------------------------------------------------
    # Initialise aligner
    # ------------------------------------------------------------------
    if no_vad and vad_breath:
        raise click.UsageError("--vad-breath needs the VAD; drop --no-vad")
    try:
        if debug:
            click.echo("Initialising aligner...")

        aligner = BFA(
            preset=None,
            model_name=resolved_model,
            ckpt_path=ckpt_path,
            lang=resolved_lang,
            phoneme_set=phoneme_set,
            g2p_device=g2p_device,
            g2p_revision=g2p_revision,
            pins=pins,
            use_dictionary=dictionary,
            g2p_rules=g2p_rules,
            choose_readings=choose_readings,
            punctuation_sil=punctuation_sil,
            duration_max=duration_max,
            device=device,
            boundary_bonus_weight=boundary_bonus_weight,
            boundary_contrast_frames=boundary_contrast_frames,
            sub_frame_onsets=sub_frame_onsets,
            min_phone_frames=min_phone_frames,
            vad=not no_vad,
            vad_breath=vad_breath,
            # --debug turns on the informational output (frame geometry, decoder settings);
            # without it only real warnings are printed.
            warn_level=2 if debug else 1,
        )

        if debug:
            click.echo("Aligner ready. Processing audio...")

        # ------------------------------------------------------------------
        # Run alignment
        # ------------------------------------------------------------------
        if textgrid_mode:
            result = aligner.process_textgrid_file(
                textgrid_path=srt_path,
                audio_path=audio_path,
                tier=tier,
                ipa=ipa,
                ts_out_path=output_path,
                textgrid_out_path=textgrid,
                vspt_path=embeddings,
                extract_embeddings=bool(embeddings),
                batch_size=1,
                debug=debug
            )
        elif srt_mode:
            result = aligner.process_srt_file(
                srt_path=srt_path,
                audio_path=audio_path,
                ts_out_path=output_path,
                vspt_path=embeddings,
                extract_embeddings=bool(embeddings),
                batch_size=1,
                debug=debug,
                ipa=ipa,
            )
        else:
            audio_wav = aligner.load_audio(audio_path)
            result_raw = aligner.process_sentence(
                text=input_text,
                audio_wav=audio_wav,
                extract_embeddings=bool(embeddings),
                debug=debug,
                audio_file=audio_path,
                ipa=ipa,
            )

            if embeddings:
                result, p_emb, _g_emb = result_raw
                import torch
                os.makedirs(os.path.dirname(os.path.abspath(embeddings)), exist_ok=True)
                torch.save(p_emb, embeddings)
            else:
                result = result_raw

            # Wrap in SRT-style envelope and save
            output_data = dict(result)
            with open(output_path, "w", encoding="utf-8") as fout:
                json.dump(output_data, fout, indent=2, ensure_ascii=False)

        if not result:
            click.echo("Error: processing returned no output.", err=True)
            raise click.Abort()

        # ------------------------------------------------------------------
        # Optional outputs
        # ------------------------------------------------------------------
        if mel_path:
            if srt_mode:
                audio_wav = aligner.load_audio(audio_path)
            saved = aligner.plot_mel_alignment(result, audio_wav, mel_path)
            click.echo(f"Mel alignment plot saved to {saved}")

        if textgrid:
            if not textgrid_mode:          # process_textgrid_file has written it, input tier included
                os.makedirs(os.path.dirname(os.path.abspath(textgrid)), exist_ok=True)
                aligner.convert_to_textgrid(result, output_file=textgrid)
            click.echo(f"TextGrid saved to {textgrid}")

        # ------------------------------------------------------------------
        # Summary
        # ------------------------------------------------------------------
        segments = result.get("segments", [])
        total_phonemes = sum(len(s.get("phoneme_ts", [])) for s in segments)
        click.echo(f"Done. {len(segments)} segment(s), {total_phonemes} phoneme(s) -> {output_path}")
        if embeddings:
            click.echo(f"Embeddings saved to {embeddings}")

    except KeyboardInterrupt:
        click.echo("\nInterrupted.", err=True)
        raise click.Abort()

    except click.Abort:
        raise

    except Exception as exc:
        click.echo(f"Error: {exc}", err=True)
        if debug:
            import traceback
            click.echo(traceback.format_exc(), err=True)
        raise click.Abort()

    if debug:
        click.echo("Completed successfully.")


# ---------------------------------------------------------------------------
# Preset help text
# ---------------------------------------------------------------------------
_PRESET_HELP = f"""\
--phoneme-set=ph66  (espeak-ng + p3cupe)
──────────────────────────────────────────────────────────────────────────────
{P3CUPE_EN}: English.  {P3CUPE_MLS7}: every other language - trained on
{' '.join(sorted(MLS7_LANGS))} (and English); the rest are aligned by nearest sounds.

English       en-us  en  en-gb  en-gb-x-rp  en-gb-scotland
European      de  fr  es  it  pt  pt-br  nl  pl  da  sv  nb  fi  cs  hu  ...
Slavic/E.Eu.  ru  uk  be  bg  ro  hr  sr  sk  sl  mk
Indic         hi  bn  ur  pa  gu  mr  ta  te  kn  ml  si
Middle East   ar  he  fa  ku  am  mt
Turkic        tr  az  kk  ky  uz  tt  tk
Other         ka  eu  id  ms  el  sq  la  eo  ...

For the full list see: https://github.com/espeak-ng/espeak-ng/blob/master/docs/languages.md
"""



def _preset_help():
    """Both preset tables: the std set's by language group, then ph66's."""
    lines = ["Supported --preset values", "",
             f"--phoneme-set=std  (ZerZabar + p4mbfa{', the default' if DEFAULT_PHONEME_SET == 'std' else ''})",
             "────────────────────────────────────────"]
    for group, codes in std_languages().items():
        lines.append(textwrap.fill("  ".join(codes), width=78, initial_indent=f"{group:<18}",
                                   subsequent_indent=" " * 18))
        own = {}
        for code in codes:
            if code in LANGUAGE_MODELS:
                own.setdefault(LANGUAGE_MODELS[code], []).append(code)
        lines.append(f"{'':<18}model: {P4MBFA_MODELS[group]}"
                     + "".join(f"; {' '.join(c)}: {m}" for m, c in own.items()))
    lines += ["", "Any spelling of these works: en-us, en-GB, pt-br, cmn, zh-Hant, ...",
              "Any other language: --lang=rare, best with a transcript in IPA (--ipa). It is",
              "aligned with mbfa-fallback, or with the model given as --model=mbfa-abjad, ...",
              "Or --phoneme-set=ph66, if espeak-ng knows the language.", "", _PRESET_HELP]
    return "\n".join(lines)


if __name__ == '__main__':
    main()
