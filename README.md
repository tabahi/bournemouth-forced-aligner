# Bournemouth Forced Aligner (BFA)

<div align="center">


[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyPI version](https://badge.fury.io/py/bournemouth-forced-aligner.svg)](https://badge.fury.io/py/bournemouth-forced-aligner)
[![License: GPLv3](https://img.shields.io/badge/License-GPLv3-yellow.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![GitHub stars](https://img.shields.io/github/stars/speech-industry/bournemouth-forced-aligner.svg)](https://github.com/speech-industry/bournemouth-forced-aligner/stargazers)

**Find where every phoneme and word starts and ends in recordings across 82 languages.**

[Getting started](#getting-started) • [Documentation](https://speech-industry.github.io/bournemouth-forced-aligner/) • [Language support](https://speech-industry.github.io/bournemouth-forced-aligner/language-support/) • [About the models](https://speech-industry.github.io/bournemouth-forced-aligner/about-models/) • [Evaluation](https://speech-industry.github.io/bournemouth-forced-aligner/evaluation/) • [Developer guide](https://speech-industry.github.io/bournemouth-forced-aligner/developer-guide/) • [Changelog](CHANGELOG.md)

</div>

BFA is a multilingual forced aligner for text and speech. It can align previously unseen languages without training, as long as the text uses a known writing system.


- The main downstream application is TTS, where exact phoneme durations are needed to convert text into speech-side frames.
- Spoken-language analysis. In addition to pronunciation accuracy and durations, BFA can provide internal embeddings and reveal confusions with other phonemes.
- Non-speech sounds. BFA's internal VAD also marks breaths, noises, and silences between speech segments. This helps TTS avoid noisy segments and learn natural pauses and breathing patterns.
- Clinical or atypical speech analysis, where each phoneme's pronunciation, along with breaths and pauses, carries important cues.
- BFA is faster on GPU. A 20-hour speech dataset is expected to align in 10 minutes on a single GPU.



![A BFA webUI preview, showing an aligned sentence over spectrogram, and a breath inhaling pause marked](docs/assets/screenshots/web-editor-readme.png)


Given speech audio and its transcript, it returns start and
end times for every phoneme and word, exported as Praat TextGrids or JSON. Pronunciations come
from built-in dictionaries and a neural grapheme-to-phoneme model (or espeak-ng for CUPE-3), so no dictionary to find and no training on your
data are needed. It also includes voice activity detection (huffvad), which can mark silences, breaths, and other noises.


## Getting started

### 1. Install

You need [Python](https://www.python.org/downloads/) 3.10 or newer. Then, in a terminal
(Command Prompt or PowerShell on Windows):

```bash
pip install bournemouth-forced-aligner
```

This works on Windows, macOS and Linux, and reads WAV, FLAC, OGG and MP3 files.

Launch the webUI after installation:
```bash
pip install bournemouth-forced-aligner[web]
balign --web
```

Then browse to `http://localhost:7860/` or run `balign --help` to see options. That shall get you started without any coding required.
The first alignment will take a few minutes as 1.3GB of model weights are downloaded from huggingface.

See [Windows Troubleshoot Guide](docs/windows-trouble.md) as it's usually not straightforward to get it working in Windows.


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

The first run downloads the required models, about 200MB, once. After that BFA works offline.

To try it on a recording that comes with BFA, download
[butterfly.wav](examples/samples/audio/109867__timkahn__butterfly.wav) and run:

```bash
balign butterfly.wav "butterfly" --preset=en-us --textgrid=butterfly.TextGrid
```

```text
  b   →    0 ms –  52 ms  (confidence: 0.89)
  ə   →   52 ms – 168 ms  (confidence: 0.09)
  t   →  168 ms – 258 ms  (confidence: 0.05)
  ɝ   →  258 ms – 351 ms  (confidence: 0.01)
  f   →  351 ms – 498 ms  (confidence: 0.28)
  ɫ   →  498 ms – 572 ms  (confidence: 0.11)
  a   →  572 ms – 826 ms  (confidence: 0.94)
  ɪ   →  826 ms – 982 ms  (confidence: 0.25)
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

This is a sample. All 82 languages, and what to know about each (tone, word segmentation), are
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
More in [examples/](examples/) and the [developer guide](https://speech-industry.github.io/bournemouth-forced-aligner/developer-guide/), which also explains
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



## Optional extras

```bash
pip install "bournemouth-forced-aligner[ja]"     # Japanese word segmentation (fugashi + unidic-lite)
pip install "bournemouth-forced-aligner[yue]"    # Cantonese word segmentation (pycantonese)
pip install "bournemouth-forced-aligner[th]"     # Thai word segmentation (pythainlp)
pip install "bournemouth-forced-aligner[ph66]"   # the espeak-ng phoneme set; also needs the espeak-ng program
pip install "bournemouth-forced-aligner[audio]"  # other audio formats (m4a, aac, mp4); also needs FFmpeg
```

To install the latest code from GitHub: `pip install git+https://github.com/speech-industry/bournemouth-forced-aligner.git`.


### Phoneme sets

BFA has two phoneme sets, each with its own models:

| `phoneme_set` | Pronunciations from | Models | Languages |
|---|---|---|---|
| **`std`** (default) | [ZerZabar](https://github.com/tabahi/zerzabar): pronunciation dictionaries, then a neural model for other words | one per writing system: `mbfa-latin`, `mbfa-cyrillic`, `mbfa-cjk`, `mbfa-japanese`, `mbfa-vietnamese`, `mbfa-thai`, `mbfa-abjad`, `mbfa-brahmic`, `mbfa-other-alphabetic` | 82, with tone, stress and length labels |
| `ph66` | espeak-ng, reduced to 66 phonemes | `CUPE-3-en` (English), `CUPE-3-mls7` (everything else) | 80+, trained on English and 7 European languages |

```bash
balign recording.wav "hello world" --preset=en-us --phoneme-set=ph66   # the most accurate English model
balign recording.wav "ˈmamə | ˈmɨla" --lang=rare --ipa                 # a language BFA has no code for
```

### Models

Each language group has its own model, downloaded from [Hugging Face](https://huggingface.co/Tabahi)
the first time it's needed: nine for the default phoneme set, three for `ph66`, and two
alternative Latin-script models. Each is a small neural network (about 15 M parameters) that
looks at 120 ms of audio at a time and estimates which phoneme is being spoken every 5 ms. How
they are trained and how a boundary is read off them: [about the models](https://speech-industry.github.io/bournemouth-forced-aligner/about-models/).

### Accuracy

Phoneme-boundary F1 on two hand-labelled English corpora (TIMIT, 6,300 read sentences; Buckeye,
255 conversational recordings), against the Montreal Forced Aligner (MFA):

| | TIMIT, within 10 ms | TIMIT, within 25 ms | Buckeye, within 25 ms |
|---|---:|---:|---:|
| BFA `CUPE-3-en` (ph66, English) | **60.7** | 79.1 | 77.2 |
| BFA `mbfa-latin` (default, 36 languages) | 55.3 | 74.4 | 71.5 |
| MFA `english_us_arpa` (English model + dictionary) | 55.2 | **80.9** | **84.3** |

- **BFA's boundaries are more precise.** The English model beats MFA within 10 ms and has a lower
  median error (7 vs 8 ms). At 25 ms MFA leads by 2 points, because BFA has more large misses.
- **One model covers 36 languages, with nothing to set up per language.** MFA needs a separate
  acoustic model and dictionary for each language.
- **Buckeye favours MFA.** Its reference boundaries were first placed by an HMM aligner with an
  ARPAbet dictionary, the same approach MFA uses, and MFA scores higher on this noisy
  conversational corpus than on clean TIMIT.

These scores are for BFA 2.3. The full analysis is on the [evaluation](https://speech-industry.github.io/bournemouth-forced-aligner/evaluation/) page.

### Speed

Time to align, on a 16-core CPU and an NVIDIA RTX A6000. BFA aligns everything in one call
with `n_jobs=4`, at its default settings:

| | 100 TIMIT clips (5 min of audio) | 10 Buckeye interviews (90 min) |
|---|---:|---:|
| BFA `CUPE-3-en`, GPU | **2.1 s** | **26 s** |
| BFA `mbfa-latin` (default), GPU | 3.3 s | 34 s |
| BFA `mbfa-latin` (default), CPU | 49 s | 562 s |
| MFA, 8 jobs, CPU | 95-154 s | 149-243 s |

- BFA needs 3-9 s to start, once per process; MFA's times include about 1 min of start-up per call.
- **On short clips, set `duration_max=10`.** Every segment is padded to `duration_max` (30 s by
  default), so 10 s is up to 2.6× faster, with the same result: 100 TIMIT clips take 0.9 s with
  a GPU and 15 s on a CPU (`CUPE-3-en`).
- On a CPU, BFA is faster than MFA on short jobs and slower on long conversational recordings
  at the default padding.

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


### Settings worth knowing

| Python / command line | |
|---|---|
| `boundary_bonus_weight` / `--boundary-bonus-weight` | How strongly boundaries are pulled towards sudden changes in the sound. The default, 15, is set for conversational speech. 0 gives better onsets for individual phonemes. |
| `duration_max=10` | Up to 2.6× faster on short clips, same result. Long segments are never cut. |
| `n_jobs=4` | Run the alignment search in 4 worker processes when one call aligns many segments (`process_segments`, `process_srt_file`). With a GPU: 2.4× faster on long recordings. Little effect on a CPU. Same output; your script needs `if __name__ == "__main__":`. |
| `low_confidence_level` | The confidence below which a phoneme counts as doubtful when flagging bad segments. |
| `punctuation_sil=False` | Stop writing a pause at commas and full stops (on by default; default phoneme set only). Without it, a pause is swallowed by the phone next to it. |
| `decoder={"word_sil": False}` | Offer a pause only at punctuation, as 2.0 did. Since 2.1 a pause may go between any two words, and breath and clicks around the speech are labelled `noise` instead of being stretched into a phone. |
| `vad_breath=True` / `--vad-breath` | Also label breath in pauses as `breath` entries. The VAD (since 2.2) is a small packaged model that tells speech from silence, breath and other noise; by default it keeps phones off breath and clicks (`vad_noise`) and lets a phone ending at a pause run on over its soft tail (`vad_trails`). |
| `vad=False` / `--no-vad` | Do not use the VAD (as 2.1); it is then not run. `vad_noise=False` or `vad_trails=False` switch off one part; `set_vad()` changes the switches later without reloading. Strengths: `decoder={"vad_trail_ms": 200}` etc., see the [developer guide](https://speech-industry.github.io/bournemouth-forced-aligner/developer-guide/#the-vad-22). |
| `fill_nonspeech=False` | Leave what no phone covers as gaps instead of `SIL` / `noise` entries (marked `"inserted": true`). |
| `warn_level=0` | Print nothing, downloads included. |

All options: `balign --help`, and the [developer guide](https://speech-industry.github.io/bournemouth-forced-aligner/developer-guide/).



### Paper

Read the full paper, [BFA: Multilingual Neural Forced Alignment with Boundary-Trained Phone Posteriors](https://arxiv.org/abs/2509.23147).
Please note that the 2025 paper titled "BFA: Real-time Multilingual Text-to-speech Forced Alignment" was withdrawn following updates to the metrics and the discovery of errors in the core alignment algorithm.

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



[Getting started](#getting-started) • [Documentation](https://speech-industry.github.io/bournemouth-forced-aligner/) • [Language support](https://speech-industry.github.io/bournemouth-forced-aligner/language-support/) • [About the models](https://speech-industry.github.io/bournemouth-forced-aligner/about-models/) • [Evaluation](https://speech-industry.github.io/bournemouth-forced-aligner/evaluation/) • [Developer guide](https://speech-industry.github.io/bournemouth-forced-aligner/developer-guide/) • [Changelog](CHANGELOG.md)

