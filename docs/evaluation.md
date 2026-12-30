# Evaluation: how accurate are BFA's boundaries?

How close BFA's phoneme onsets come to hand-labelled ones on two English corpora, how well it places word starts in 14
languages, and how long it takes. The harness is described in [evaluation methods](evaluation-methods.md). The raw scores
are in [`evaluation/results/`](../evaluation/results/).

**BFA is a multilingual aligner**: one model aligns many languages, from text alone. The reference point on this page is the
Montreal Forced Aligner (MFA), which works the other way: one acoustic model and one pronunciation dictionary, built for a
single language. Its scores show what a dedicated single-language system reaches. They are not a like-for-like comparison.

For a comparison with other phone-level aligners on TIMIT and Buckeye, with exact transcripts and with a speech
recogniser's, see the [FA-Bench leaderboard](https://www.olewave.com/en/leaderboard/fa-bench#fa-phone).
Tests with corrupted transcripts and audio are in the [paper](https://arxiv.org/abs/2509.23147).

## Summary

- **One model, many languages, no dictionary.** `mbfa-latin` covers 36 trained languages (49 through its G2P). Nine such
  models cover the 83 languages of the std set, and one more is for English alone.
- **It holds up across languages.** On word starts in 13 languages, BFA's default models average 76.7% within 25 ms, and MFA,
  with a separate model for each language, 78.3%. See [Word starts in 14 languages](#word-starts-in-14-languages).
- **On read speech, a multilingual model is as precise as a dedicated English one.** Within 10 ms on TIMIT, `mbfa-latin` (36 languages)
  scores 56.5 F1, as much as the better of MFA's two English models (56.5). `mbfa-fallback`, which never heard English, scores
  55.3, level with the other (55.2).
- **On read speech, its English models are the most precise.** `CUPE-3-en` reaches 60.7 F1 within 10 ms on TIMIT and `mbfa-english` 59.0,
  with a median error of 7 ms. Within 25 ms they score 79.1 and 78.0, and MFA's models 78.6 and 80.9.
- **It does not need to have heard the language.** Models trained with no English at all align English within 1.7 points of
  `mbfa-latin` on TIMIT and 1.0 on Buckeye (F1 @25). See [Languages](#languages-one-model-no-english-needed).
- **It is fast.** With a GPU, start-up included, 100 TIMIT clips are done 10-25× sooner than with MFA and 10 Buckeye interviews
  3-10× sooner. On a CPU, TIMIT is done 2-8× sooner; for long conversations there, set `duration_max=10`. See [Cost](#cost).

On conversational Buckeye MFA scores higher (F1 @25 84-85, against 75-77 for BFA's English models). Its labels started from an HMM
aligner of the same kind as MFA.

**Which model for English.** `mbfa-english`, the default, is the best std model: 2.2 points above `mbfa-latin` on TIMIT and
3.2 on Buckeye (F1 @25). The ph66 models (`CUPE-3-en`, `CUPE-3-en-base`) are another 1.1-1.7 points ahead, only
because std splits diphthongs and affricates in two. See [Why the std models score lower](#why-the-std-models-score-lower).

## Setup

| | TIMIT | Buckeye |
|---|---|---|
| speech | read sentences, studio | conversational interviews |
| scored | all 6,300 clips (TRAIN + TEST) | all 255 recordings (40 speakers), cut into 33,670 segments of ~2.3 s |
| hand-labelled onsets | 223,864 | 840,116 |

Every model was run on the full corpus at BFA's decoder defaults (`presets.DECODER_DEFAULTS`):
- minimum phone duration 6 frames;
- soft duration 10 frames;
- contrast window 33 frames;
- onset bonus 15, for every model;
- the pause and noise terms of 2.1 and the voice activity detector of 2.2.

Each method was asked to align only the words of the transcript. Three settings differ from the
library defaults, all the harness's choice:

- **Frame-grid onsets** (`sub_frame_onsets: false`): onsets sit on the 5 ms frame grid rather
  than at the interpolated posterior crossing that the library uses by default.
- **No SIL at punctuation** (`punctuation_sil: false`, std models). The decoder can still place a pause
  between any two words.
- **Batches of 16 segments**, each padded to 30 s (`duration_max: 30`). Scores move slightly with
  batch composition, because the decoder takes its class prior over the whole batch.

MFA 3.4.3 ran with two pretrained English setups:
- the `english_us_arpa` acoustic model and dictionary;
- the `english_mfa` acoustic model with the `english_us_mfa` dictionary.

Each speaker's segments were in their own folder, which turns on MFA's per-speaker adaptation.
On Buckeye MFA returned no phones for a few segments. Its two setups were therefore scored on
838,709 and 839,016 boundaries rather than 840,116.

### How a boundary is scored

For every segment, the scorer takes the onset of every predicted speech phone and every
hand-labelled onset. It matches the two lists one-to-one in time order with an edit-distance
alignment, and counts a hit where a matched pair is within the tolerance. No phoneme label is
compared, so a correctly timed boundary between the wrong phones still counts.
[`evaluation/LABEL_MAPPING.md`](../evaluation/LABEL_MAPPING.md) explains how each corpus's labels
become reference boundaries.

Two scores follow from the hits:

- **F1** combines recall (the share of hand-labelled onsets that were hit) and precision (the
  share of predicted onsets that were hits).
- **R-value** (Räsänen, Laine and Altosaar, Interspeech 2009) combines recall with
  *over-segmentation*, the number of predicted onsets over the number labelled, minus one. It
  is 1 for a perfect result. It punishes placing too many or too few onsets more directly than
  F1 does, so it is the usual companion to F1 in phone segmentation.

Both are in the CSVs at 10, 25 and 50 ms (`f1_*`, `r_value_*`).

## Results

The best BFA score in each column is in bold. MFA, below, is the single-language reference.

### TIMIT

| method | trained on | phoneme set | F1 @10 | F1 @25 | F1 @50 | R @10 | R @25 | recall @25 | precision @25 | median error | predicted / labelled |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `CUPE-3-en` | English | ph66 | **60.7** | 79.1 | 88.8 | **0.67** | **0.82** | 76.1 | 82.3 | **7 ms** | 0.93 |
| `CUPE-3-en-base` | English | ph66 | 60.3 | **79.5** | **89.2** | 0.66 | **0.82** | 76.6 | **82.8** | **7 ms** | 0.93 |
| `CUPE-3-mls7` | 7, no English | ph66 | 55.9 | 73.8 | 85.1 | 0.63 | 0.77 | 71.0 | 76.8 | 8 ms | 0.93 |
| `mbfa-english` | English | std | 59.0 | 78.0 | 87.8 | 0.65 | 0.81 | **77.3** | 78.7 | **7 ms** | 0.98 |
| `mbfa-latin` | 36 | std | 56.5 | 75.8 | 86.8 | 0.63 | 0.79 | 75.1 | 76.5 | 8 ms | 0.98 |
| `mbfa-latin-benchmark` | 36 | std | 56.9 | 76.0 | 86.7 | 0.63 | 0.80 | 75.3 | 76.7 | 8 ms | 0.98 |
| `mbfa-latin-noEnglish` | 35, no English | std | 55.2 | 74.1 | 85.2 | 0.62 | 0.78 | 73.4 | 74.7 | 8 ms | 0.98 |
| `mbfa-fallback` | 63, no English | std | 55.3 | 74.2 | 85.3 | 0.62 | 0.78 | 73.6 | 74.9 | 8 ms | 0.98 |
| *MFA `english_us_arpa`* | English | ARPAbet | 55.2 | 80.9 | 90.4 | 0.62 | 0.83 | 77.0 | 85.1 | 8 ms | 0.90 |
| *MFA `english_mfa`* | English | IPA | 56.5 | 78.6 | 89.1 | 0.63 | 0.81 | 73.8 | 84.0 | 8 ms | 0.88 |

### Buckeye

| method | trained on | phoneme set | F1 @10 | F1 @25 | F1 @50 | R @10 | R @25 | recall @25 | precision @25 | median error | predicted / labelled |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `CUPE-3-en` | English | ph66 | **53.9** | **77.2** | **89.2** | **0.59** | **0.79** | 81.0 | **73.7** | 9 ms | 1.10 |
| `CUPE-3-en-base` | English | ph66 | 53.5 | 77.0 | 89.1 | **0.59** | **0.79** | 80.8 | 73.6 | 9 ms | 1.10 |
| `CUPE-3-mls7` | 7, no English | ph66 | 48.8 | 70.8 | 84.4 | 0.54 | 0.74 | 74.3 | 67.7 | 10 ms | 1.10 |
| `mbfa-english` | English | std | 53.3 | 75.4 | 85.9 | 0.56 | 0.74 | **82.4** | 69.5 | **8 ms** | 1.19 |
| `mbfa-latin` | 36 | std | 50.7 | 72.2 | 83.8 | 0.54 | 0.72 | 78.9 | 66.5 | 9 ms | 1.19 |
| `mbfa-latin-benchmark` | 36 | std | 50.9 | 72.4 | 83.9 | 0.54 | 0.72 | 79.1 | 66.7 | 9 ms | 1.19 |
| `mbfa-latin-noEnglish` | 35, no English | std | 49.9 | 71.2 | 83.1 | 0.53 | 0.71 | 77.8 | 65.6 | 9 ms | 1.19 |
| `mbfa-fallback` | 63, no English | std | 50.0 | 71.5 | 83.3 | 0.53 | 0.71 | 78.1 | 65.9 | 9 ms | 1.19 |
| *MFA `english_us_arpa`* | English | ARPAbet | 60.6 | 84.3 | 92.1 | 0.65 | 0.86 | 87.3 | 81.5 | 8 ms | 1.07 |
| *MFA `english_mfa`* | English | IPA | 63.6 | 85.3 | 93.2 | 0.69 | 0.87 | 85.9 | 84.7 | 7 ms | 1.01 |

The columns:
- *R* is the R-value.
- *Median error* is taken over matched boundaries.
- *Predicted / labelled* is the number of predicted onsets over the number of hand-labelled
  ones. Above 1 means the method placed boundaries the transcribers did not mark.

R-value ranks the methods as F1 does, with one difference. It penalises the extra onsets of
the std models on Buckeye (1.19 predicted per labelled onset) a little harder than F1 does.
R @25 there is 0.71-0.74, against 0.74-0.79 for the ph66 models.

### Word starts in 14 languages

[WildPhonemes](https://doi.org/10.5281/zenodo.24484757) v1.0.0: 1,203 Common Voice clips in 14 languages, recorded by volunteers on their own
microphones. Share of word starts within 25 ms of the reference, at BFA's defaults (measured on 2026-12-29).

| language | clips | default model | default model, score (95% interval) | `mbfa-fallback`: one model for all | reference: MFA, one model per language |
|---|---:|---|---:|---:|---:|
| English | 95 | `mbfa-english` | 74.0 (70.9–77.1) | 69.6 | 78.0 |
| Spanish | 97 | `mbfa-latin` | 82.0 (79.2–84.8) | 80.5 | 84.3 |
| French | 96 | `mbfa-latin` | 74.5 (71.5–77.4) | 73.2 | 80.9 |
| Russian | 95 | `mbfa-cyrillic` | 85.9 (84.0–87.8) | 81.0 | 85.1 |
| Greek | 94 | `mbfa-other-alphabetic` | 80.1 (77.8–82.4) | 76.2 | 74.3 |
| Korean | 61 | `mbfa-other-alphabetic` | 84.6 (81.7–87.2) | 75.2 | 85.6 |
| Vietnamese | 24 | `mbfa-vietnamese` | 73.7 (68.6–78.6) | 67.6 | 69.1 |
| Thai | 98 | `mbfa-thai` | 85.4 (83.0–87.6) | 79.9 | 86.7 |
| Tamil | 83 | `mbfa-brahmic` | 63.2 (59.0–67.2) | 58.6 | 44.6 |
| Arabic | 98 | `mbfa-abjad` | 65.6 (62.4–68.8) | 62.0 | 75.1 |
| Urdu | 97 | `mbfa-abjad` | 80.2 (78.0–82.3) | 78.3 | 85.0 |
| Japanese | 82 | `mbfa-japanese` | 83.2 (81.1–85.1) | 78.9 | — ¹ |
| Cantonese | 94 | `mbfa-cjk` | 75.9 (73.2–78.5) | 78.5 | 87.0 |
| Mandarin | 89 | `mbfa-cjk` | 70.7 (68.2–73.2) | 70.6 | 82.7 ¹ |

¹ MFA splits Japanese and Mandarin into other words than the reference. In Mandarin it is scored on the 1,068 of 1,555 word starts
that exist in both (BFA there: 71.9). In Japanese only 72 of 1,854 do, so it is left out.

- **Nine models, and `mbfa-english`, cover these 14 languages and 69 more**, with nothing to set up per language. Over the 13 languages with an MFA score, BFA averages
  76.7 and MFA 78.3 (Mandarin on the shared word starts).
- **BFA's best results against MFA are in Tamil (63.2 and 44.6), Greek (80.1 and 74.3) and Vietnamese (73.7 and 69.1).** MFA's lead is
  largest in Cantonese, Mandarin and Arabic.
- **`mbfa-fallback` aligns all 14 with a single model.** It never heard English, Greek or Urdu, and scores 69.6, 76.2 and 78.3 there.
  In Cantonese it is ahead of the default model.
- `mbfa-urdu` and `mbfa-abjad` are level on Urdu (80.5 and 80.2).

How to read it:

- **Word edges only.** The phone boundaries inside words were placed with BFA's model, so scoring them would favour BFA.
- **All clips are scored.** Some of them were also used to choose the checkpoints of `mbfa-latin`, `mbfa-english`, `mbfa-abjad`,
  `mbfa-urdu` and `mbfa-fallback` (not to train them). It makes no visible difference: these models do no better on the clips that chose
  them than on the others (−0.5 points on average, measured against MFA on the same clips).
- **The reference** started from the midpoint of the BFA 2.1 and MFA alignments and was then corrected by annotators. That may favour
  MFA and 2.2's `mbfa-latin`, the model BFA 2.1 used, over newer models.
- **MFA** is the pretrained `*_mfa` model where there is one. For Greek, Tamil, Arabic, Urdu and Cantonese it was trained on
  Common Voice, the source of these clips.

#### English: mbfa-english or mbfa-latin

The BFA models on the 95 English clips (1,121 word starts):

| model | trained on | within 25 ms (95% interval) |
|---|---|---:|
| `mbfa-english` | English | 74.0 (70.9–77.1) |
| `mbfa-latin` | 36 languages | 73.1 (70.2–75.9) |
| `CUPE-3-en` (ph66) | English | 71.4 (68.4–74.4) |
| `mbfa-fallback` | 63 languages, no English | 69.6 (66.6–72.6) |

`mbfa-english`, the default, is clearly ahead of `mbfa-fallback` (+4.5, +2.1 to +6.9) and level with `mbfa-latin` here (+1.0, −1.2 to
+3.1). On the far larger TIMIT and Buckeye it leads `mbfa-latin` by 2.2 and 3.2 points ([above](#timit)).



### What changed since 2.0

F1 @25 at the defaults of each version:

| | TIMIT, 2.0 | TIMIT, 2.3 | Buckeye, 2.0 | Buckeye, 2.3 |
|---|---:|---:|---:|---:|
| `CUPE-3-en` | 76.8 | 79.1 | 74.2 | 77.2 |
| `CUPE-3-en-base` | 77.2 | 79.5 | 73.7 | 77.0 |
| `CUPE-3-mls7` | 71.9 | 73.8 | 67.5 | 70.8 |
| `mbfa-latin`, the model of 2.0-2.2 | 72.6 | 74.4 | 68.4 | 71.5 |
| `mbfa-latin`, the new model of 2.3 | | 75.8 | | 72.2 |
| `mbfa-latin-benchmark` | 74.2 | 76.0 | 69.4 | 72.4 |
| `mbfa-latin-noEnglish` | 72.1 | 74.1 | 68.1 | 71.2 |

- **Every model gained**, by 1.8-2.4 points on TIMIT and 2.9-3.3 on Buckeye. Most of it came with the
  decoder of 2.1 and 2.2: BFA 2.2.1 already has over 85% of the old `mbfa-latin`'s gain.
- **The new `mbfa-latin`** adds 1.4 points on TIMIT and 0.6 on Buckeye.
- **The G2P of 2.3 adds a little.** The old `mbfa-latin` in 2.2.1, with the same decoder and the old G2P,
  scores 74.2 and 71.2 (in 2.3: 74.4 and 71.5). The new G2P writes slightly fewer phones, and precision rises (by
  0.5 and 0.7 points) while recall stays level on TIMIT and falls by 0.4 on Buckeye.

## Languages: one model, no English needed

Neither corpus above has non-English boundary labels, so the scores here are all on English.
Three results still speak to the other languages.

- **`mbfa-latin-noEnglish`** was trained like the `mbfa-latin` of 2.2, on the same languages minus
  English. It aligns English, a language it has never heard, within 0.4 points F1 @25 of that model on TIMIT and on
  Buckeye, and within 1.7 and 1.0 of the new `mbfa-latin`. A
  language's share of the training data matters little once the model covers its writing
  system and its sounds.
- **`mbfa-fallback`** was trained on 63 languages from every writing system, with no English either. It
  scores the same: 74.2 on TIMIT and 71.5 on Buckeye.
- **`CUPE-3-mls7`** was trained from random weights on seven European languages from MLS, with
  no English. It reaches F1 @25 73.8 on TIMIT and 70.8 on Buckeye, level with
  `mbfa-latin-noEnglish` (74.1 and 71.2). `CUPE-3-en` is the same network continued on
  LibriSpeech.

All point the same way: one model per writing system aligns a new language with no dictionary
and no acoustic model of its own. See [Language support](language-support.md) for the languages
each model was trained on.

## Cost

Seconds to align, in BFA 2.0.1 and in 2.3.0, on the same machine and clips: an AMD Threadripper PRO 5975WX pinned to 16 cores
(32 threads) and, for the GPU rows, one NVIDIA RTX A6000.

- **BFA** aligned all the clips in one `process_segments` call, in batches of 16, with 16 torch threads. Start-up is not included.
- **MFA** 3.4.3 ran `mfa align` with 8 jobs, once with all clips in one folder and once with a folder per speaker. Its time
  is the whole call, start-up included. It was not repeated for 2.3.
- Each figure is the median of three passes. "—" means not measured.

**100 TIMIT clips** (5.2 min of audio, one sentence each)

| system | device | `duration_max` | `n_jobs=1`: 2.0.1 | 2.3.0 | `n_jobs=4`: 2.0.1 | 2.3.0 |
|---|---|---:|---:|---:|---:|---:|
| `CUPE-3-en` | GPU | 10 s | 2.1 | 2.7 | **0.9** | **1.5** |
| `CUPE-3-en` | GPU | 30 s | 3.6 | 4.1 | 2.1 | 2.8 |
| `mbfa-latin` | GPU | 30 s | 5.0 | 5.7 | 3.3 | 3.6 |
| `mbfa-english` | GPU | 30 s | — | 5.7 | — | 3.6 |
| `CUPE-3-en` | CPU | 10 s | 15.9 | 16.3 | 15.4 | 14.2 |
| `CUPE-3-en` | CPU | 30 s | 42.7 | 43.7 | 39.8 | 41.4 |
| `mbfa-latin` | CPU | 30 s | 54.7 | 48.5 | 48.8 | 44.8 |

MFA: `english_mfa` 95 s in one folder and 112 s per speaker, `english_us_arpa` 128 and 154 s.

**10 Buckeye interviews** (90.2 min of audio, 1,264 segments)

| system | device | `duration_max` | `n_jobs=1`: 2.0.1 | 2.3.0 | `n_jobs=4`: 2.0.1 | 2.3.0 |
|---|---|---:|---:|---:|---:|---:|
| `CUPE-3-en` | GPU | 10 s | 47.5 | 46.9 | **12.9** | **18.4** |
| `CUPE-3-en` | GPU | 30 s | 60.9 | 63.7 | 25.7 | 32.4 |
| `mbfa-latin` | GPU | 30 s | 69.7 | 85.0 | 33.5 | 42.6 |
| `mbfa-english` | GPU | 30 s | — | 84.8 | — | 42.4 |
| `CUPE-3-en` | CPU | 10 s | 245 | — | 188 | 187 |
| `mbfa-latin` | CPU | 30 s | 579 | — | 562 | 583 |

MFA: `english_mfa` 206 s in one folder and 149 s per speaker, `english_us_arpa` 243 and 186 s.

- **With a GPU, 2.3 takes 1.0-1.2× the time of 2.0.1** with `n_jobs=1` and 1.1-1.7× with `n_jobs=4`. The network takes as
  long as before. New since 2.0.1 are the detector of silence, breath and noise (5.5 s for the 10 interviews) and, in the std
  models, the choice between the readings of a heteronym (3 s). The std models' decoder also takes longer.
- **On a CPU nothing much changed** (11% faster to 4% slower), because the network is almost all of the time.
- **Start-up** is 2-5 s per process: imports, the model, the first clip and the `n_jobs` workers. MFA spends 59-100 s on
  start-up and setup in every call.

**What to choose**

- **Align many clips in one call**: `process_segments` with all your clips, or `process_srt_file` with a whole transcript.
- **With a GPU, set `n_jobs=4`.** The decoder runs in worker processes while the GPU works on the next batch: 2.0-2.5×
  faster on Buckeye, with identical output.
- **On short segments, set `duration_max=10`.** Every segment is padded to `duration_max`, so 10 s instead of 30 s is up to
  2.9× faster (TIMIT on a CPU: 41.4 → 14.2 s) with identical onsets. Segments longer than `duration_max` are decoded whole,
  never cut.
- **For long conversations on a CPU**, 10 s padding matters most: it brings BFA to 0.8-1.3× MFA's time on Buckeye, against
  2.4-3.9× at the default 30 s. The effect of 10 s padding on Buckeye's scores was not measured.

## Analysis

On TIMIT, `CUPE-3-en` places more onsets within 10 ms than either MFA model (F1 60.7, against 55.2 and 56.5), with a median error
of 7 ms against 8. BFA has a few more large misses, so the mean error is about the same (13.0 ms and 12.6-12.7), and from 25 ms on
`english_us_arpa` is ahead.

TIMIT also labels most stops as two intervals, a closure and a release (`tcl t`). Both
aligners place one onset per stop from the text, so one TIMIT boundary in ten (22,624 of
225,282 speech-phone onsets) is a release that neither can match one-to-one. This caps recall
for every method alike. The onset bonus pulls stop onsets towards the burst. That raises
boundary F1, but lowers accuracy when each phone's own onset is what you need: see
[About the models](about-models.md#the-onset-bonus).


### Why the std models score lower

On F1 @25, `mbfa-english` is 1.1-1.7 points below the two English CUPE-3 models, and `mbfa-latin` 3.3-5.0. Two separate
things are in that gap:

1. **Diphthongs and affricates are two tokens in std.** The std phoneme set writes /aɪ/ as
   `a ɪ` and /tʃ/ as `t ʃ`, so the std models place an onset inside every diphthong and
   affricate. ph66 has one token for each, as the corpora do. The predicted / labelled ratio shows it:
   0.98 vs 0.93 on TIMIT, and 1.19 vs 1.10 on Buckeye.

    The scorer can merge them (`merge_two_token_phones: true` in `evaluate.yaml`):

    | F1 @25 | TIMIT | TIMIT, merged | Buckeye | Buckeye, merged |
    |---|---:|---:|---:|---:|
    | `mbfa-english` | 78.0 | **80.4** | 75.4 | 77.0 |
    | `mbfa-latin` | 75.8 | 77.2 | 72.2 | 72.4 |
    | `CUPE-3-en` (nothing to merge) | 79.1 | 79.1 | 77.2 | **77.2** |

    For `mbfa-english` this is the whole gap: merged, it is ahead of `CUPE-3-en` on TIMIT and level on Buckeye. For
    `mbfa-latin` it is under half of the gap on TIMIT and very little of it on Buckeye. The tables above leave the merge
    off, so every method is scored on the onsets it actually emits.
2. **Training data.** `CUPE-3-en` heard 500 h of English. `mbfa-latin` heard 273 h across 36 languages, 7 h of them English.
   `mbfa-english` shows how little English is needed: 9.1 h of it, on top of a multilingual model that had
   heard none, gain 3.8 points on TIMIT and 4.0 on Buckeye over `mbfa-fallback`, the model it started from.

For English, `mbfa-english` is the default and gives tone, stress and length labels. `BFA(preset="en-us", phoneme_set="ph66")`
gives one token per diphthong and the highest unmerged scores.

### Per phone class

Mean absolute error (ms) of matched onsets, by manner class. These columns are filled the same way
for every method (`mn_*` in the CSVs).

| | vowels | voiceless stops | voiced stops | voiceless fricatives | voiced fricatives | nasals | laterals | rhotics | glides |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **TIMIT** `CUPE-3-en` | 12.1 | 11.3 | 15.4 | 10.2 | 12.5 | 12.2 | 20.6 | 17.6 | 16.6 |
| TIMIT `mbfa-english` | 14.7 | 12.4 | 14.6 | 9.8 | 11.6 | 11.6 | 18.0 | 18.3 | 13.2 |
| TIMIT `mbfa-latin` | 15.8 | 13.9 | 15.2 | 10.7 | 12.5 | 12.6 | 19.2 | 18.2 | 14.1 |
| TIMIT MFA `english_us_arpa` | 11.3 | 11.1 | 14.6 | 13.4 | 12.7 | 10.8 | 17.6 | 18.7 | 16.7 |
| **Buckeye** `CUPE-3-en` | 14.5 | 14.2 | 12.8 | 12.4 | 14.1 | 13.0 | 21.7 | 21.1 | 17.2 |
| Buckeye `mbfa-english` | 13.7 | 14.3 | 13.0 | 12.5 | 13.4 | 12.2 | 18.3 | 19.6 | 15.5 |
| Buckeye `mbfa-latin` | 15.3 | 15.2 | 14.2 | 13.3 | 14.8 | 13.6 | 18.6 | 20.4 | 16.3 |
| Buckeye MFA `english_us_arpa` | 10.6 | 11.2 | 11.9 | 11.4 | 10.8 | 10.6 | 16.7 | 16.6 | 14.3 |

The hardest boundaries are the same for everyone: laterals and rhotics, whose onsets
are gradual transitions with no acoustic edge.

On TIMIT, `CUPE-3-en`:
- beats `english_us_arpa` on voiceless fricatives (by 3 ms) and rhotics (by 1 ms);
- is within a millisecond of it on vowels, stops, voiced fricatives and glides;
- has its largest deficits on laterals (3 ms) and nasals (1.5 ms).

### Confidence

Mean per-phone confidence over each corpus (the model's peak posterior inside each phone's
segment):

| | `CUPE-3-en` | `CUPE-3-en-base` | `CUPE-3-mls7` | `mbfa-english` | `mbfa-latin` | `mbfa-latin-benchmark` | `mbfa-latin-noEnglish` | `mbfa-fallback` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TIMIT | 0.54 | 0.41 | 0.29 | 0.42 | 0.25 | 0.21 | 0.22 | 0.23 |
| Buckeye | 0.45 | 0.34 | 0.25 | 0.32 | 0.20 | 0.17 | 0.17 | 0.19 |

The models are trained towards a target with deliberate entropy, so these numbers are far below
1.0 even where the alignment is right. Each model also has its own scale, so compare
confidences within one model, never across models.

As a per-phone error detector, confidence is weak (measured with BFA 2.0). Call a predicted onset bad when it is
unmatched or more than 50 ms off. Low confidence then picks out bad onsets at AUROC 0.56-0.63,
and the 10% of onsets with the lowest confidence are bad 1.3-2.2× as often as the rest. It is
more useful at the level of a whole clip, as a flag for a failed segment. See
[About the models](about-models.md#confidence).

## What is not measured here

- **Phone boundaries in languages other than English.** Neither corpus has any. The other languages have scores for
  [word starts](#word-starts-in-14-languages) only. `CUPE-3-mls7` is scored here on English, a language it never heard: that shows
  how well it transfers, not how well it aligns German or French.
- **Sub-frame onsets**, the library default. These runs use the 5 ms frame grid.

## Reproducing

```bash
python evaluation/dataset/timit_parser.py       # ground truth, once
python evaluation/dataset/buckeye_parser.py
python evaluation/process_alignments.py         # align (the experiments in evaluate.yaml)
python evaluation/compute_metrics.py            # score into local/results/results_<dataset>.csv
```

The timing benchmark is not part of this harness.

See [evaluation methods](evaluation-methods.md) for the configuration, run naming, caching
and parallel runs.
