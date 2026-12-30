# Bournemouth Forced Aligner (BFA)

<div align="center">


[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyPI version](https://badge.fury.io/py/bournemouth-forced-aligner.svg)](https://badge.fury.io/py/bournemouth-forced-aligner)
[![License: GPLv3](https://img.shields.io/badge/License-GPLv3-yellow.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![GitHub stars](https://img.shields.io/github/stars/speech-industry/bournemouth-forced-aligner.svg)](https://github.com/speech-industry/bournemouth-forced-aligner/stargazers)

**Find where every phoneme and word starts and ends in recordings across 83 languages.**

[Getting started](#getting-started) • [Documentation](https://speech-industry.github.io/bournemouth-forced-aligner/) • [Language support](https://speech-industry.github.io/bournemouth-forced-aligner/language-support/) • [About the models](https://speech-industry.github.io/bournemouth-forced-aligner/about-models/) • [Evaluation](https://speech-industry.github.io/bournemouth-forced-aligner/evaluation/) • [Developer guide](https://speech-industry.github.io/bournemouth-forced-aligner/developer-guide/) • [Changelog](https://github.com/speech-industry/bournemouth-forced-aligner/blob/main/CHANGELOG.md)

</div>

BFA is a multilingual forced aligner. Given a recording and its transcript, it returns the start and end time of every phoneme
and word, as a Praat TextGrid or JSON. It finds the pronunciations itself, so you need no dictionary and no training on your data.
It can also align languages it was never trained on, from text in a writing system it knows or from [IPA](#6-text-already-in-ipa).

![The BFA web interface: a sentence aligned over its spectrogram, with a breath marked in the pause](https://raw.githubusercontent.com/speech-industry/bournemouth-forced-aligner/main/docs/assets/screenshots/web-editor-readme.png)

What it is used for:

- **Text-to-speech.** TTS training needs the exact duration of each phoneme. [BreathFlow-TTS](https://github.com/tabahi/BreathFlow-TTS) is
  a TTS project built on BFA's alignments, with [audio samples](https://tabahi.github.io/BreathFlow-TTS).
- **Spoken-language analysis.** Besides durations, BFA gives a confidence and an embedding for each phoneme, and shows which other phonemes
  the model confused it with.
- **Pauses, breaths and noise.** A built-in voice activity detector marks silence and noise between the words, and breaths if you ask for
  them (`--vad-breath`), so a TTS model can learn natural pauses and avoid noisy stretches.
- **Clinical or atypical speech**, where the timing of each phoneme, breath and pause matters.
- **Large datasets.** With one GPU, 20 hours of speech take about 10 minutes.

> **New in 2.3**
>
> - Pronunciations now come from our own G2P library, [ZerZabar](https://github.com/tabahi/zerzabar), in place of CharsiuG2P. espeak-ng is
>   still available through the [`ph66` phoneme set](#phoneme-sets).
> - Words with several pronunciations, such as *record* or *live*, are aligned with each one, and BFA keeps the one that fits the audio
>   best. This works in English, French, Russian, Mandarin and Urdu, and is on by default (`choose_readings=True`). ZerZabar can also choose
>   [from the text alone](https://github.com/tabahi/zerzabar/blob/main/introduction.md#heteronyms), which is much slower.
> - English has its own model, `mbfa-english`, and you can [pin](#tips-for-good-results) your own pronunciations.
>
> Everything else is in the [changelog](https://github.com/speech-industry/bournemouth-forced-aligner/blob/main/CHANGELOG.md).

## Getting started

### 1. Install

You need [Python](https://www.python.org/downloads/) 3.10 or newer. Then, in a terminal
(Command Prompt or PowerShell on Windows):

```bash
pip install bournemouth-forced-aligner
```

This works on Windows, macOS and Linux, and reads WAV, FLAC, OGG and MP3 files.

On Windows, see the [Windows guide](https://github.com/speech-industry/bournemouth-forced-aligner/blob/main/docs/windows-trouble.md) if `balign` is not found or a DLL fails to load.

**Prefer not to use the command line?** Install the web interface, then align and correct recordings in your browser:

```bash
pip install "bournemouth-forced-aligner[web]"
balign --web
```

It opens at `http://localhost:7860/` ([guide](https://speech-industry.github.io/bournemouth-forced-aligner/web-interface/)).

### 2. Align one recording

```bash
balign recording.wav "the words spoken in the recording" --preset=en-us --textgrid=recording.TextGrid
```

- `recording.wav` is your audio file.
- The text in quotes is what is said in the recording, written out in ordinary spelling.
- `--preset=en-us` is the language: American English here. See [step 3](#3-other-languages) for others.
- `--textgrid=recording.TextGrid` writes a TextGrid you can open in [Praat](https://www.fon.hum.uva.nl/praat/),
  with a `phonemes` tier and a `words` tier.

BFA also writes `recording.vs.json` next to the audio, with the same times and more detail.

The first run downloads the models for the language, about 165 MB for English, once. After that BFA works offline.

To try it on a recording that comes with BFA, download
[butterfly.wav](https://github.com/speech-industry/bournemouth-forced-aligner/blob/main/examples/samples/audio/109867__timkahn__butterfly.wav) and run:

```bash
balign butterfly.wav "butterfly" --preset=en-us --textgrid=butterfly.TextGrid
```

```text
  b   →    0 ms –  58 ms  (confidence: 0.23)
  ə   →   58 ms – 168 ms  (confidence: 0.29)
  t   →  168 ms – 258 ms  (confidence: 0.22)
  ɝ   →  258 ms – 362 ms  (confidence: 0.69)
  f   →  362 ms – 458 ms  (confidence: 0.85)
  ɫ   →  458 ms – 503 ms  (confidence: 0.20)
  a   →  503 ms – 762 ms  (confidence: 0.60)
  ɪ   →  762 ms – 902 ms  (confidence: 0.74)
```

Phonemes are written in IPA. The confidence says how sure the model is of each phoneme. Compare
it between phonemes of one recording, not as an absolute score: a correctly placed phoneme often
reads below 0.5 ([why](https://speech-industry.github.io/bournemouth-forced-aligner/about-models/#confidence)).

### 3. Other languages

Change `--preset`:

```bash
balign aufnahme.wav "guten Morgen" --preset=de --textgrid=aufnahme.TextGrid
```

| | | | |
|---|---|---|---|
| `en-us` English (US) | `en-GB` English (UK) | `de` German | `fr` French |
| `es` Spanish | `pt` Portuguese | `it` Italian | `nl` Dutch |
| `ru` Russian | `uk` Ukrainian | `pl` Polish | `tr` Turkish |
| `zh` Mandarin | `yue` Cantonese | `ja` Japanese | `ko` Korean |
| `vi` Vietnamese | `th` Thai | `ar` Arabic | `fa` Persian |
| `hi` Hindi | `ur` Urdu | `el` Greek | `sw` Swahili |

This is a sample. All 83 languages, and what to know about each (tone, word segmentation), are
on the [language support](https://speech-industry.github.io/bournemouth-forced-aligner/language-support/) page, or run `balign --list-presets`.
Japanese, Cantonese and Thai need one extra install step, listed [below](#optional-extras).

### 4. A long recording

For a recording with many sentences, such as an interview, put the transcript in a JSON file.
Give each stretch of speech its start and end time in seconds:

```json
{"segments": [
  {"start": 0.0, "end": 4.2, "text": "so where did you grow up"},
  {"start": 4.6, "end": 9.8, "text": "in a small town near the coast"}
]}
```

```bash
balign interview.wav interview.json --preset=en-us --textgrid=interview.TextGrid
```

The times don't need to be exact, but each stretch must contain all of its words (a little
silence on either side is fine). BFA finds the phonemes inside each stretch.
[Whisper](https://github.com/openai/whisper) and most speech-to-text tools write this format
(with extra fields, which BFA ignores).

A Praat TextGrid works too, with each labelled interval as one stretch:
`balign interview.wav interview.TextGrid --tier=sentences --textgrid=aligned.TextGrid`.

### 5. From Python

```python
from bournemouth_aligner import BFA

aligner = BFA(preset="en-us")
audio = aligner.load_audio("butterfly.wav")
result = aligner.process_sentence("butterfly", audio)

for ph in result["segments"][0]["phoneme_ts"]:
    print(ph["ipa_label"], round(ph["start_ms"]), round(ph["end_ms"]), round(ph["confidence"], 2))

aligner.convert_to_textgrid(result, output_file="butterfly.TextGrid")
```

For a transcript file: `aligner.process_srt_file("interview.json", "interview.wav", ts_out_path="interview.vs.json")`.
More in [examples/](https://github.com/speech-industry/bournemouth-forced-aligner/tree/main/examples) and the [developer guide](https://speech-industry.github.io/bournemouth-forced-aligner/developer-guide/), which also explains
every field of the JSON output.

#### Many files at once

Aligning all your files in one call is much faster than one call per file. With a GPU, also set
`n_jobs=4`: the alignment search then runs in 4 worker processes while the GPU works on the next
batch. The output is the same.

```python
import json
from bournemouth_aligner import BFA

if __name__ == "__main__":                    # needed when n_jobs > 1
    aligner = BFA(preset="en-us", n_jobs=4)
    names = ["interview1", "interview2"]
    transcripts = [json.load(open(n + ".json")) for n in names]
    audio = [aligner.load_audio(n + ".wav") for n in names]

    results = aligner.process_segments(transcripts, audio)    # one call for every file
    for name, result in zip(names, results):
        aligner.convert_to_textgrid(result, output_file=name + ".TextGrid")
```

### 6. Text already in IPA

If you have a phonetic transcription, add `--ipa` and BFA aligns it as written. Separate words with spaces and mark pauses with `|`:

```bash
balign butterfly.wav "ˈbʌɾɚflaɪ" --preset=en-us --ipa
balign recording.wav "ˈmamə | ˈmɨla" --lang=rare --ipa     # a language BFA has no code for
```

In Python: `aligner.process_sentence("ˈbʌɾɚflaɪ", audio, ipa=True)`. More under
[already-phonemized input](https://speech-industry.github.io/bournemouth-forced-aligner/language-support/#already-phonemized-input).

## Optional extras

```bash
pip install "bournemouth-forced-aligner[ja]"     # Japanese word segmentation (fugashi + unidic-lite)
pip install "bournemouth-forced-aligner[yue]"    # Cantonese word segmentation (pycantonese)
pip install "bournemouth-forced-aligner[th]"     # Thai word segmentation (pythainlp)
pip install "bournemouth-forced-aligner[ph66]"   # the espeak-ng phoneme set; also needs the espeak-ng program
pip install "bournemouth-forced-aligner[audio]"  # other audio formats (m4a, aac, mp4); also needs FFmpeg
```

To install the latest code from GitHub: `pip install git+https://github.com/speech-industry/bournemouth-forced-aligner.git`.

## Phoneme sets and models

### Phoneme sets

BFA has two phoneme sets, each with its own models:

| `phoneme_set` | Pronunciations from | Models | Languages |
|---|---|---|---|
| **`std`** (default) | [ZerZabar](https://github.com/tabahi/zerzabar): pronunciation dictionaries, then a neural model for other words | `mbfa-english` for English, then one per writing system: `mbfa-latin`, `mbfa-cyrillic`, `mbfa-cjk`, `mbfa-japanese`, `mbfa-vietnamese`, `mbfa-thai`, `mbfa-abjad`, `mbfa-brahmic`, `mbfa-other-alphabetic` | 83, with tone, stress and length labels |
| `ph66` | espeak-ng, reduced to 66 phonemes | `CUPE-3-en` (English), `CUPE-3-mls7` (everything else) | 80+, trained on English and 7 European languages |

```bash
balign recording.wav "hello world" --preset=en-us --phoneme-set=ph66   # the most accurate English model
```

### Models

BFA downloads the model a language needs from [Hugging Face](https://huggingface.co/Tabahi) the first time you use it. There are 17:

- **`std`**: one for English, nine for the writing systems, and `mbfa-fallback` for languages without a code (`--lang=rare`).
- **`ph66`**: three, two for English and one for every other language.
- **Alternatives**, used only if you name them with `--model`: two for the Latin script and one for Urdu.

Each is a small neural network (about 15 M parameters) that looks at 120 ms of audio at a time and estimates every 5 ms which phoneme
is being spoken. How they are trained and how a boundary is read off them: [about the models](https://speech-industry.github.io/bournemouth-forced-aligner/about-models/).

## Accuracy

Phoneme-boundary F1 on two hand-labelled English corpora (TIMIT, 6,300 read sentences; Buckeye,
255 conversational recordings):

| | trained on | TIMIT, within 10 ms | TIMIT, within 25 ms | Buckeye, within 25 ms |
|---|---|---:|---:|---:|
| `CUPE-3-en` (ph66) | English | **60.7** | **79.1** | **77.2** |
| `mbfa-english` (std, the default for English) | English | 59.0 | 78.0 | 75.4 |
| `mbfa-latin` (std) | 36 languages | 56.5 | 75.8 | 72.2 |
| `mbfa-fallback` (std) | 63 languages, no English | 55.3 | 74.2 | 71.5 |
| *for reference: MFA `english_us_arpa`* | English, with a dictionary | 55.2 | 80.9 | 84.3 |

*Bold: the best BFA model. The Montreal Forced Aligner (MFA) uses one acoustic model and one dictionary per language.*

- **One model, many languages.** `mbfa-latin` aligns 36 languages with nothing to set up, and within 10 ms on TIMIT it scores
  higher than this English-only MFA model. `mbfa-fallback`, which never heard English, is level with it.
- **Across 13 languages** of volunteer recordings, BFA's default models place 76.7% of word starts within 25 ms on average, and MFA, with a
  separate model for each language, 78.3% ([table](https://speech-industry.github.io/bournemouth-forced-aligner/evaluation/#word-starts-in-14-languages)).
- **Buckeye** scores favour MFA: its labels started from an aligner of the same kind.

These scores are for BFA 2.3. The [FA-Bench leaderboard](https://www.olewave.com/en/leaderboard/fa-bench#fa-phone) compares
phone-level aligners on the same two corpora. The full analysis is on the [evaluation](https://speech-industry.github.io/bournemouth-forced-aligner/evaluation/) page.

## Speed

Time to align, on a 16-core CPU and an NVIDIA RTX A6000. BFA aligns everything in one call
with `n_jobs=4`, at its default settings:

| | 100 TIMIT clips (5 min of audio) | 10 Buckeye interviews (90 min) |
|---|---:|---:|
| BFA `CUPE-3-en`, GPU | **2.8 s** | **32 s** |
| BFA `mbfa-english` (std), GPU | 3.6 s | 42 s |
| BFA `mbfa-latin` (std), GPU | 3.6 s | 43 s |
| BFA `mbfa-latin` (std), CPU | 45 s | 583 s |
| MFA, 8 jobs, CPU | 95-154 s | 149-243 s |

- BFA needs 2-5 s to start, once per process; MFA's times include about 1 min of start-up per call.
- **On short clips, set `duration_max=10`.** Every segment is padded to `duration_max` (by default 30 s in
  Python and 60 s on the command line), so 10 s instead of 30 s is up to 2.9× faster, with the same result: 100 TIMIT clips take 1.5 s with
  a GPU and 14 s on a CPU (`CUPE-3-en`).
- On a CPU, BFA is faster than MFA on short jobs. For long conversational recordings, set `duration_max=10` there too: at the
  default padding they take longer than with MFA.

Full timings: [evaluation](https://speech-industry.github.io/bournemouth-forced-aligner/evaluation/#cost).

## Tips for good results

- **The text must match the audio.** Every phoneme of the text is placed somewhere, so a word that
  isn't spoken gets squeezed into its neighbours. Segments that went badly are flagged in the
  JSON as `coverage_analysis["bad_alignment"]`.
- **Numbers and acronyms are read out** ("1984", "50%", "NHS"), but write out currency, symbols and
  abbreviations such as "Dr.".
- **Fix a wrong pronunciation with a pin**: `BFA(preset="en-us", pins={"Islington": "ˈɪzlɪŋtən"})`, or
  `--pins my_pins.tsv`. See [Pins](https://speech-industry.github.io/bournemouth-forced-aligner/language-support/#pins).
- **Shorter stretches align better.** A stretch of any length is aligned in one pass, but
  memory use climbs steeply with length, and a transcript split into sentences works best.
- **The phonemes come from a dictionary-style pronunciation of the text**, not from what the
  speaker actually said. Reduced or dialectal pronunciations are aligned against the standard form.

## Settings worth knowing

| Python | Command line | |
|---|---|---|
| `duration_max=10` | `--duration-max=10` | Up to 2.9× faster on short clips, same result. Long segments are never cut. |
| `n_jobs=4` | | Search in 4 worker processes: 2× faster on long recordings with a GPU, little effect on a CPU. |
| `vad_breath=True` | `--vad-breath` | Label breaths in pauses as `breath`. |
| `vad=False` | `--no-vad` | Do not use the voice activity detector. |
| `choose_readings=False` | `--first-reading` | Take the G2P's first pronunciation of a word instead of testing each against the audio. |
| `boundary_bonus_weight=0` | `--boundary-bonus-weight=0` | Better onsets for individual phonemes. The default, 15, is set for conversational speech. |

More settings: [getting started](https://speech-industry.github.io/bournemouth-forced-aligner/getting-started/#settings-worth-knowing), the
[developer guide](https://speech-industry.github.io/bournemouth-forced-aligner/developer-guide/) and `balign --help`.

## Paper

Read the full paper, [BFA: Multilingual Neural Forced Alignment with Boundary-Trained Phone Posteriors](https://arxiv.org/abs/2509.23147).
The 2025 paper titled "BFA: Real-time Multilingual Text-to-speech Forced Alignment", was withdrawn following updates to the metrics and the discovery of errors in the core alignment algorithm.

```bibtex
@misc{bfa2026,
      title={BFA: Multilingual Neural Forced Alignment with Boundary-Trained Phone Posteriors},
      author={Abdul Rehman and Jingyao Cai and Jian-Jun Zhang and Xiaosong Yang},
      year={2026},
      eprint={2509.23147},
      archivePrefix={arXiv},
      primaryClass={eess.AS},
      url={https://arxiv.org/abs/2509.23147},
}
```

[Getting started](#getting-started) • [Documentation](https://speech-industry.github.io/bournemouth-forced-aligner/) • [Language support](https://speech-industry.github.io/bournemouth-forced-aligner/language-support/) • [About the models](https://speech-industry.github.io/bournemouth-forced-aligner/about-models/) • [Evaluation](https://speech-industry.github.io/bournemouth-forced-aligner/evaluation/) • [Developer guide](https://speech-industry.github.io/bournemouth-forced-aligner/developer-guide/) • [Changelog](https://github.com/speech-industry/bournemouth-forced-aligner/blob/main/CHANGELOG.md)

