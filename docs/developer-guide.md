# BFA developer guide

This guide is for working on BFA's code. It covers how a call flows through the
package, the rules the code depends on, the full API and CLI reference, the output format, and
how to test and extend the library. For using BFA, [getting started](getting-started.md) is enough.

> **v2 breaks compatibility with v1.** The acoustic models (p3cupe / p4mbfa instead of
> CUPE-2i / model3a), the decoder (a segmental Viterbi instead of a CTC lattice), the default phoneme
> set (`std`), the output format and many constructor arguments have all changed. v1 checkpoints do not
> load. The last 1.x release is 1.1.5 (`pip install "bournemouth-forced-aligner<2"`). The
> [CHANGELOG](../CHANGELOG.md) lists every removed and renamed name.

## Repository layout

```text
bournemouth_aligner/
  core.py              BFA: the public class. Model loading, batching, routing, output assembly
  presets.py           phoneme set + language -> model name. The ONLY place model names appear
  hub.py               every download (models, G2P), through huggingface_hub's cache
  extractors.py        load_extractor(): a model on disk -> CupeExtractor | MbfaExtractor
  vad.py               energy VAD behind detect_speech_segments(); the aligner does not use it
  huffvad/             the decoder's VAD: a 129k-parameter speech/silence/breath/noise frame
                       classifier, its checkpoint (huffvad.pt, shipped) and post.py (after-decoding steps)
  utils.py             confidences, frame -> ms, embedding pooling, TextGrid, mel plot
  cli.py               the `balign` command
  segmental/           what both model families share
    windowing.py         120 ms windows / 80 ms stride, cosine-taper stitching, frame geometry
    extractor.py         checkpoint/release loading, BaseExtractor.encode_clip (forward pass)
    aligner.py           the segmental Viterbi, sub-frame onset readout (port of training loss.py)
  p3cupe/              ph66 model family: model.py (CupeCNN), extractor.py
  p4mbfa/              std model family:  model.py (MbfaCNN, 3 heads), extractor.py (+ inventory check)
  phonemizers/         one per phoneme set, behind one interface
    base.py              Inventory: a head's label space (ids, groups, SIL, pad, output keys)
    std.py               ZerZabar: text -> words -> IPA -> gold -> language-group tokens
    ph66.py              espeak-ng + the ph66 mapper (imported lazily)
  ipamappers/          the ph66 mapper and espeak-ng phonemizer
  g2p.py               the one module that imports ZerZabar (the G2P library): pins, languages, models
  helpers/mel_spec.py  vocoder-compatible mel spectrogram
  cpp_onnx/            v1 ONNX/C++ port, not updated for v2 (see the end of this page)
evaluation/            the TIMIT/Buckeye benchmark harness (see docs/evaluation-methods.md)
tests/                 pytest suite + tests/test_buckeye.py (a quick experiment script)
tools/upgrade_zerzabar.py    moves BFA to another ZerZabar release, if the tests pass
examples/              runnable scripts, one per entry point
docs/                  this documentation: the site at speech-industry.github.io/bournemouth-forced-aligner (mkdocs.yml)
```

## How an alignment runs

```text
BFA(preset="de")
 └─ load_model ─ presets.get_std_preset("de") -> ("mbfa-latin", "de", "latin")
                 hub.resolve_model -> $BFA_MODEL_DIR, ./models, HF cache, Hub
                 load_extractor -> MbfaExtractor (family read from config.json)
                 make_phonemizer("std", "de") -> StdPhonemizer, Inventory "std/latin"
                 extractor.check_inventory(inventory)      # refuses a mismatched token list
                 _resolve_decoder()                        # model's decoder + overrides

process_segments(srt_data, audio_wavs)
 ├─ phonemize every segment        text -> {local_ph, gold_phg, eipa, tone, ..., word_num}
 ├─ chop_wav                       cut, downmix, RMS-normalise, pad to duration_max
 ├─ route by length                > duration_max         -> align_segment_whole (unpadded)
 │                                 otherwise              -> batches of batch_size
 ├─ extract_timestamps_from_segment_batch
 │    encode_clip                  windows -> trunk -> heads -> stitched [B, T, C] logits (+ flux)
 │    log_softmax, move to CPU
 │    segmental.align_batch        Viterbi path -> onsets -> refine_onsets (sub-frame)
 │    groups                       take the PHONEME segmentation (no second DP)
 │    _calculate_confidences       peak posterior inside each phone's own segment
 │    convert_to_ms                frame * 5.0 ms + segment start
 └─ post_process_segment           phoneme_ts / group_ts / words_ts, coverage_analysis
```

`process_sentence`, `process_sentences_batch` and `process_srt_file` are thin wrappers around
`process_segments`.

Three details matter when you change this path:

- **A batch is retried one segment at a time** (`_align_slice`) if any of its segments cannot be
  aligned, so one bad segment does not cost the whole batch.
- **The DP always runs on CPU**, with torch pinned to one thread for its duration
  (`segmental.aligner._single_threaded`). The first call at 32 threads on a loaded machine
  took 34-117 s. At one thread it takes 1.7 s.
- **Groups are a relabelling of the phonemes.** `group_ts` reuses the phoneme boundaries. Only the group
  confidences come from the group head.

## Rules the code depends on

Each of these has a comment where it is enforced. Breaking one usually fails silently, which is why
they are listed here.

1. **`time_ms(frame f) = f × 5.0`, exactly.** The window stride (80 ms) must be a whole number of
   output frames. `windowing.frames_geometry` raises otherwise. Every conv kernel must be odd,
   or every timestamp shifts by half a frame. The `model.py` self-tests check this with a click at a known sample.
2. **The decoder is the training decoder.** `segmental/aligner.py` is a port of
   `bfa_models/<family>/loss.py`'s Viterbi. Change it there first, or both stop matching.
3. **Decoder settings come from the model.** Constructor arguments default to `None`, meaning the
   model's `config.json` `decoder` values. A new decoder knob must follow the same rule
   (`segmental.extractor.DECODER_KEYS`).
4. **SIL is not a constant.** It is id 0 in ph66 and 1 in std. It is always passed as `sil_class` from
   the `Inventory`. Ragged batches are padded with `Inventory.pad_id` (`<blank>` in std, the unused
   `noise` slot in ph66). Never pad with std's `noise`, which is a real label there.
5. **A model must match its label space.** `check_inventory` compares a release's stored
   token list (p4mbfa) or phoneme list (p3cupe) with this installation's tables. A mismatch
   would decode without error and return the wrong phonemes.
6. **Model names live only in `presets.py`.** `core.py` never tests a model name.
7. **The cache comes first.** `hub.py` loads anything already in the huggingface_hub cache
   without contacting the Hub. `warn_level=0` prints nothing at all, downloads included.
8. **No compatibility shims.** v2 is a clean release. When renaming or removing something,
   delete the old spelling outright and update the tests and docs. Do not keep aliases.
9. **ZerZabar is pinned, twice.** The library in `pyproject.toml` and its models' commit in `g2p.py`
   are only changed by `tools/upgrade_zerzabar.py`. Only `g2p.py` imports `zerzabar`, so a change
   in its API is dealt with there. The token tables come from it, and a changed table invalidates
   every released mbfa model (`check_inventory` refuses them, `tests/test_zerzabar.py` fails first).

## API reference

### Constructor

```python
BFA(
    preset="en-us",               # language code; picks the language and, through it, the model
    phoneme_set=None,             # "std" (default) | "ph66"; None = default, or what the model is
    model_name=None,              # a published model by name, or any HF repo id in the same layout
    ckpt_path=None,               # a model on disk: release directory or training checkpoint
    lang="en-us",                 # language code; overrides the preset's language
    g2p_model_dir=None,           # std: a local folder of ZerZabar models (default $ZERZABAR_MODELS / the Hub)
    g2p_device=None,              # std: device for the G2P (default: `device`)
    g2p_cache_size=None,          # std: word readings remembered (default 500k; 0 = unbounded)
    g2p_revision=None,            # std: branch/tag/commit of the G2P models (default: the newest)
    pins=None,                    # std: your own pronunciations: {word: ipa}, a pin file, ...
    use_dictionary=True,          # std: dictionary before the neural model (False: the model alone)
    g2p_rules=True,               # std: acronyms, possessives and hyphenated words by rule
    punctuation_sil=True,         # std: write a SIL at pause punctuation
    decoder=None,                 # dict of decoder settings over the defaults (see below)
    fill_nonspeech=True,          # label uncovered stretches as inserted SIL / noise
    vad=True,                     # use the VAD at all (False: not run, as 2.1)
    vad_noise=True,               # keep the text's phones off what the VAD calls non-speech
    vad_trails=True,              # phone ends at a pause run on over the trailing speech
    vad_breath=False,             # label breath in pauses
    duration_max=30,              # padding width (s) of the batched path; longer segments run alone
    device="auto",                # "auto" | "cpu" | "cuda" | "mps"
    boundary_bonus_weight=None,   # onset bonus; None = 15; 0 = off
    boundary_contrast_frames=None,# onset bonus contrast window, 5 ms frames; None = 33
    sub_frame_onsets=True,        # interpolate onsets at the posterior crossing
    min_phone_frames=None,        # duration floor in 5 ms frames; None = the model's (6)
    soft_phone_frames=None,       # soft duration frames above the floor; None = the model's (10)
    bad_confidence_threshold=0.6, # share of low-confidence phones that flags a segment
    low_confidence_level=None,    # None = the family's level (0.2 CUPE-3, 0.1 mbfa)
    warn_level=1,                 # 0 silent, 1 warnings, 2 + progress bars, geometry, decoder
    n_jobs=1,                     # worker processes for the Viterbi; -1 = every CPU
)
```

**Model priority:** `ckpt_path` → `model_name` → `preset`. A model decides the phoneme set by itself
(p3cupe → ph66, p4mbfa → std). Asking for one set and passing a model of the other raises. With
`preset=None` and no model, only phonemization works until `load_model()` is called.

| parameter | notes |
|---|---|
| `preset`, `lang` | `lang` is overridden by `preset` only while it is still the default. std takes BCP 47 / ISO 639-3 / espeak spellings ([language support](language-support.md)). ph66 takes espeak-ng codes. |
| `model_name` | `mbfa-latin`, `mbfa-latin-benchmark`, `mbfa-latin-noEnglish`, `mbfa-cyrillic`, `mbfa-cjk`, `mbfa-japanese`, `mbfa-vietnamese`, `mbfa-thai`, `mbfa-abjad`, `mbfa-brahmic`, `mbfa-other-alphabetic`, `mbfa-english`, `mbfa-urdu`, `mbfa-fallback`, `CUPE-3-en`, `CUPE-3-en-base`, `CUPE-3-mls7`, or a repo id. |
| `ckpt_path` | A p4mbfa model also fixes the language group, so `lang` must belong to that group, or be `rare`. `mbfa-fallback` takes any language. |
| `pins`, `use_dictionary`, `g2p_rules` | [How a word is read](language-support.md#how-a-word-is-read). An aligner with pins keeps a G2P instance of its own; the others share one. |
| `duration_max` | Memory against batch size. Short segments are padded to this width, which dominates CPU time on short clips (100 TIMIT clips on a CPU in one call: 40 s at 30, 15 s at 10, identical onsets). It never truncates. |
| `boundary_bonus_weight` | Helps boundary F1 on read speech, and hurts per-phone onset accuracy and spontaneous speech with ph66 models. See [the onset bonus](about-models.md#the-onset-bonus). |
| `min_phone_frames` | If a segment cannot fit its text at this floor, it gets a shorter floor automatically. |
| `low_confidence_level` | Confidence scales differ per model ([confidence](about-models.md#confidence)). |
| `n_jobs` | Above 1, `process_segments` (and `process_sentences_batch`, `process_srt_file`) hands each batch's Viterbi to a pool of worker processes while the model runs on the next batch. Workers load no model, and the output is identical to `n_jobs=1`. It helps only when one call holds more than `batch_size` segments, or segments longer than `duration_max`, and mostly with the network on a GPU: 10 Buckeye interviews take 32 s instead of 64 s at `n_jobs=4`. On a CPU the network is the cost, and it changes little. 4 is enough. Workers are started with "spawn", so a script that sets it needs `if __name__ == "__main__":`. `close()` stops the pool. |

### Methods

| method | what it does |
|---|---|
| `load_audio(path_or_tensor, sr=None)` | Load and resample to 16 kHz. RMS normalisation happens later, per segment. |
| `process_sentence(text, wav, extract_embeddings=False, do_groups=False, debug=False, audio_file=None, ipa=False)` | One sentence. Returns `{"phoneme_set", "lang", "segments": [one]}`. `ipa=True`: the text is IPA. |
| `process_sentences_batch(texts, wavs, ...)` | One result dict per (text, wav). |
| `process_segments(srt_data, wavs, extract_embeddings=False, do_groups=False, batch_size=16, debug=False)` | Many clips × many timed segments. The main entry point. With embeddings, returns `(results, phoneme_embs, group_embs)`. A segment with an `ipa` key is aligned from that IPA, one with `gold_ph` (std) from those indices. |
| `process_srt_file(srt_path, audio_path, ts_out_path=None, extract_embeddings=False, vspt_path=None, do_groups=False, batch_size=16, debug=False, ipa=False)` | Whisper-style JSON transcript + audio file → result (written to `ts_out_path`). |
| `process_textgrid_file(textgrid_path, audio_path, tier=None, ipa=False, ts_out_path=None, textgrid_out_path=None, ...)` | Each labelled interval of one TextGrid tier is a segment. `textgrid_out_path` writes phonemes + words + the input tier. |
| `textgrid_segments(textgrid_path, tier=None, ipa=False)` | (static) The tier's labelled intervals as segments, and the tier: `(segments, tier)`. |
| `phonemize_sentence(text)` | The phonemizer's output. See below. |
| `phonemize_ipa(ipa)` | The same dict for an IPA transcription, without the G2P or espeak-ng, in either set. Warns about phonemes that cannot be aligned as written. See [language support](language-support.md#already-phonemized-input). |
| `pin(word, ipa)` / `unpin(word)` | (std) Fix the pronunciation of a word in the current language, or undo it. |
| `extract_timestamps_from_segment_batch(wavs, wav_lens, phoneme_sequences, ...)` | The low-level call: padded waveforms + id sequences → 7-tuples `(id, start_frame, end_frame, target_idx, confidence, start_ms, end_ms)`. |
| `load_model(preset=..., model_name=None, ckpt_path=None)` | Switch model, and the language if none was given explicitly. |
| `phonemizer.set_backend(language=...)` | Switch language within the current language group (std) or espeak voice (ph66). The model stays: from English (`mbfa-english`) use `load_model(preset=...)`. |
| `detect_speech_segments(wav)` | The energy VAD: `[(start_s, end_s), ...]`. |
| `convert_to_textgrid(result, output_file=None, include_confidence=False, xmax=None, extra_tiers=None)` | Praat TextGrid with phoneme, word and group tiers over every segment, gaps as empty intervals. Returns the string when `output_file` is None. |
| `plot_mel_alignment(result, wav, save_path, ...)` | Mel spectrogram with the alignment drawn on it. |
| `extract_mel_spectrum(wav, sr, vocoder_config)` | HiFi-GAN / BigVGAN-compatible mel, `(frames, mels)`. |
| `framewise_assortment(aligned_ts, total_frames, frames_per_second, gap_contraction=5, select_key="phoneme_id")` | Timestamps → one label per mel frame, for TTS duration targets. |
| `compress_frames(frames)` / `decompress_frames(rle)` | Run-length encoding of frame labels. |
| `download_model(model_name, local_dir=None)` | Resolve a model to a local path. |
| `close()` | Stop the `n_jobs` worker pool. The aligner stays usable; the pool restarts when next needed. |

`aligner.phonemes_key` / `aligner.phoneme_groups_key` give the per-set key names (`local_ph` /
`gold_phg` in std, `ph66` / `pg16` in ph66).

### `phonemize_sentence`

```python
r = BFA().phonemize_sentence("butterfly")          # std / latin
r["eipa"]      # ['b', 'ə', 't', 'ɝ', 'f', 'ɫ', 'a', 'ɪ']   IPA phonemes as the G2P wrote them
r["mipa"]      # same: the token each one mapped to (differs only on backoff)
r["local_ph"]  # [22, 21, 9, 97, 19, 43, 4, 17]             ids in the 'latin' token list
r["gold_phg"]  # [5, 2, 4, 1, 7, 10, 3, 1]                  15 phoneme groups
r["stress"]    # [0, 1, 0, 0, 0, 0, 2, 0]                   also "tone", "length"
r["words"], r["word_num"], r["n_folded"]                    # n_folded: tokens folded to <unk>

r = BFA(phoneme_set="ph66").phonemize_sentence("butterfly")
r["eipa"]      # ['b', 'ʌ', 'ɾ', 'ɚ', 'f', 'l', 'aɪ']       espeak-ng IPA
r["ph66"]      # [29, 10, 58, 9, 43, 56, 23]
r["pg16"]      # [7, 2, 14, 2, 8, 13, 5]
```

## Output format

```json
{
  "phoneme_set": "std/latin",
  "lang": "en",
  "segments": [{
    "start": 0.0, "end": 1.26, "text": "butterfly",
    "local_ph": [...], "gold_phg": [...], "ipa": [...], "word_num": [...], "words": ["butterfly"],
    "tone": [...], "stress": [...], "length": [...],
    "phoneme_ts": [
      {"phoneme_id": 22, "phoneme_label": "b", "ipa_label": "b",
       "start_ms": 0.0, "end_ms": 57.5, "confidence": 0.23,
       "target_seq_idx": 0, "index": 0, "tone": 0, "stress": 0, "length": 0}
    ],
    "group_ts": [{"group_id": 5, "group_label": "stop_voiced", "start_ms": 0.0, "end_ms": 52.5, "confidence": 0.46, "target_seq_idx": 0, "index": 0}],
    "words_ts": [{"word": "butterfly", "start_ms": 0.0, "end_ms": 982.5, "confidence": 0.33, "local_ph": [...], "ipa": [...]}],
    "coverage_analysis": {"target_count": 8, "aligned_count": 8, "missing_count": 0, "extra_count": 0,
                          "coverage_ratio": 1.0, "missing_phonemes": [], "extra_phonemes": [],
                          "bad_alignment": false}
  }]
}
```

- `phoneme_set` names the inventory every id belongs to (`"ph66"` or `"std/<group>"`). The same
  number is a different phoneme in each.
- ph66 segments use `ph66` / `pg16` instead of `local_ph` / `gold_phg`, have no `tone` /
  `stress` / `length`, and `words_ts[].ph66` instead of `words_ts[].local_ph`.
- With `fill_nonspeech=True` (the default since 2.1) `phoneme_ts` tiles the whole segment: what no
  phone of the text covers - before the first word, after the last, a pause between words - is
  labelled `SIL` or `noise` (breath, lip and tongue clicks; decided from the audio's energy, since
  no model predicts its `noise` class). These entries have `"inserted": true`,
  `"auto": "nonspeech"`, `target_seq_idx: -1`, `index: -1`, `confidence` = peak SIL posterior, and belong to no
  word - the convention of the web editor. Filter on `inserted` to get the text's phones only.
- With `vad_breath=True` (off by default) a stretch of a pause the VAD calls breath
  is an entry of its own: `phoneme_label` / `ipa_label` `"breath"`, `"inserted": true`,
  `"auto": "breath"`, `phoneme_id` the model's `noise` id (ph66: SIL's), `confidence` = mean
  P(breath) over it. See [The VAD](#the-vad-22).
- `target_seq_idx` is the phone's index in the phonemized sequence. A position that is missing from
  `phoneme_ts` is a `SIL` the path skipped (the speaker did not pause there). Words are matched to phones by
  `target_seq_idx`, not by position.
- `group_ts` is filled only with `do_groups=True`.
- `coverage_analysis["bad_alignment"]` is set when more than `bad_confidence_threshold` of a
  segment's phones (over 60 phones) fall below `low_confidence_level`, or when confidence is
  healthy at the start of a segment and collapses at the end (an alignment that ran away from its audio).
- `phoneme_label` is the model's token, and `ipa_label` is what the phonemizer wrote. A
  phoneme split into two entries (ph66: `ɑːɹ`; std: `ɔ͡ɪ`) has `ipa_label: "-"` on the second. The
  TextGrid joins the two into one interval.


## Pauses and non-speech (2.1)

The decoder offers an optional SIL at **every word boundary**, not only at punctuation, and
treats audio that is not speech explicitly. All of it is set through `decoder={...}`
(defaults in `presets.DECODER_DEFAULTS`):

| key | default | |
|---|---|---|
| `word_sil` | `True` | an optional SIL between every two words; `False` = only at punctuation (2.0) |
| `word_sil_frames` | 4 | its soft minimum duration (5 ms frames) |
| `boundary_bonus_cap` | 2.0 | ceiling on the onset bonus's z-score; `None` = unbounded (2.0). A click or breath onset before the first word was worth ~100 nats and dragged the first phone onto it |
| `sil_bonus` | `False` | whether entering a SIL collects the onset bonus |
| `energy_weight`, `energy_db`, `energy_db_fric` | 2, 25, 40 | vowels/sonorants lose `energy_weight` nats per 10 dB a frame lies more than `energy_db` dB under the clip's speech level (fricatives and h: `energy_db_fric`; stops never) |
| `voicing_weight`, `voicing_threshold` | 0.5, 0.4 | vowels/sonorants lose `voicing_weight` nats per 0.1 of periodicity under the threshold |
| `filler_penalty`, `filler_db` | 3, 25 | on frames quieter than `-filler_db` dB, SIL may take the model's best class at that many nats less |
| `class_prior_scale` | 1.0 | hybrid-HMM prior scale |
| `click_penalty` | `None` | penalty for text phones on isolated clicks (≤100 ms, ≥50 ms quiet before, ≥20 ms after); off |

`decoder={"word_sil": False, "boundary_bonus_cap": None, "sil_bonus": True, "energy_weight": 0,
"voicing_weight": 0, "filler_penalty": None}` with `fill_nonspeech=False, vad=False` reproduces
2.0.2.

## The VAD (2.2)

The acoustic models have a `noise` class but were never trained on noise, and their SIL is
reluctant by design, so a click or a breath can still pull a phone onto itself (a /k/ that
starts on a mouse click). `bournemouth_aligner.huffvad` is a separate, small frame classifier
for exactly that question: for every 5 ms frame, calibrated probabilities of `speech`,
`silence`, `human` (breath and other body noise) and `nonhuman` (clicks, bumps, background).
It is 129k parameters, non-causal (+-1.28 s of context), gain-independent, and costs about
0.5 s per minute of audio on the CPU. Its checkpoint ships with the package. It is run once per
segment, on the segment's own audio, and only when a setting below needs it. Its speech vs
non-speech decision is the reliable part; `silence` vs `nonhuman` is not a sharp line.

It is switched with `BFA()` arguments, or later with `set_vad()` (no reload); `vad_settings()`
says what is on:

```python
aligner = BFA(preset="en-us")                       # vad_noise and vad_trails on, breath off
aligner = BFA(preset="en-us", vad_breath=True)      # also label breath
aligner = BFA(preset="en-us", vad=False)            # no VAD (as 2.1): it is not run
aligner.set_vad(trails=False)                       # one part off, from the next call on
```

On the command line: `--no-vad`, `--vad-breath`. The strengths are decoder settings
(`decoder={...}`); a switch that is off sets its strength to 0, one that is on uses the value
below or yours:

| key | default | |
|---|---|---|
| `vad_noise_weight` | 2.0 | (`vad_noise`) every class but SIL loses this many nats per nat of log odds that a frame is not speech (`shape_emissions`) |
| `vad_noise_threshold` | 0.0 | log odds of non-speech where that starts |
| `vad_trail_ms` | 500 | (`vad_trails`) after decoding, a text phone that ends at a pause grows over the speech the VAD hears right after it, at most this long, when that speech stops inside the pause or at the segment's end |
| `vad_trail_threshold` | 2.0 | log odds of speech a frame needs for that |
| `vad_breath_prob`, `vad_breath_min_ms` | 0.7, 200 | (`vad_breath`) how sure the VAD must be that a stretch of a pause is breath (top class, at least this likely), and how long it must last |

- **The noise term** only penalises the text's phones, never SIL, and only where the VAD leans
  non-speech. In heavy noise the VAD calls most pauses speech (babble: 80% of silence frames), so
  the term fades out instead of doing harm.
- **The end extension** fixes phone ends BFA leaves short at a pause (trailing edges, soft
  final consonants). It only acts when the speech run stops inside the pause and a frame the VAD
  calls non-speech follows within 50 ms, or the run reaches the segment's end; a pause between
  words that sounds like speech all the way (babble, music, reverberation) is left alone. Onsets
  never move.
- **Short gaps.** `fill_nonspeech` covers a gap too short to be a pause (under 40 ms, or under
  120 ms next to a stop, its closure) with the phone next to it. When the VAD has run, a gap it
  calls non-speech on most frames is kept and labelled SIL instead.
- **Breath labels** split the inserted SIL / noise entries and never touch the text's phones. Off by default.
- Confidences, and the long-audio break check (`break_conf`), still read the acoustic model's
  own posteriors, not the shaped scores.



**What else the VAD works with** (the same utterances, clean, white noise and babble). The 2.1
decoder terms (`energy_weight`, `voicing_weight`, `filler_penalty`) still help with the VAD on:
all three off lowered onset F1 by up to 0.8 points and raised the phone time on reference
silence by up to 8 points; the voicing term matters most. `fill_nonspeech`'s gap closing put
phones over 4-8 points more of the reference silence than leaving gaps open; keeping the gaps
the VAD calls non-speech (above) recovered up to 5 of them (CUPE-3-en test, clean: 45% -> 39%)
with onset F1 unchanged in all 12 cells and speech coverage within 0.15 points. A 500 ms trail
cap against 100 ms: the same onsets and pause ends on these utterances, whose pauses are short.

## Command line

```text
balign AUDIO TEXT_OR_SRT [OUTPUT] [options]
```

`TEXT_OR_SRT` is a quoted sentence, or the path of a Whisper-style JSON
(`{"segments": [{"start", "end", "text"}]}`) or a Praat `.TextGrid`, which is detected when the
file exists. In a TextGrid each labelled interval of the tier is one segment. `OUTPUT` defaults to
`<audio>.vs.json`.

| option | default | |
|---|---|---|
| `--preset LANG` | `en-us` | language; picks the model |
| `--phoneme-set std\|ph66` | `std` | with `--model` / `--ckpt-path`: what that model is |
| `--lang CODE` | from preset | override the language only |
| `--model NAME` | from preset | published model or HF repo id |
| `--ckpt-path PATH` | — | release directory or training checkpoint |
| `--device auto\|cpu\|cuda` | `auto` | |
| `--g2p-device DEVICE` | `--device` | std only |
| `--punctuation-sil / --no-punctuation-sil` | on | std only |
| `--ipa` | off | the transcript is IPA: aligned as written, no G2P or espeak-ng |
| `--tier NAME` | first tier with text | TextGrid input: tier name or 1-based number |
| `--duration-max FLOAT` | **60** | padding width of the batched path (the Python default is 30) |
| `--boundary-bonus-weight FLOAT` | 15 | `0` = off |
| `--boundary-contrast-frames INT` | 33 | onset bonus contrast window, 5 ms frames |
| `--sub-frame-onsets / --frame-grid-onsets` | sub-frame | |
| `--min-phone-frames INT` | model's | |
| `--textgrid PATH` | — | also write a Praat TextGrid (with TextGrid input, the input tier too) |
| `--mel-path PATH` | — | `.png` plot or `.pt` tensor of the mel + alignment |
| `--embeddings PATH` | — | pooled per-phoneme embeddings (`.pt`) |
| `--debug` | off | per-segment progress |
| `--list-presets` | | print both sets' languages and exit |
| `--version` | | |

`balign` aligns one file per call, so it has no `--n-jobs` option. To align many files, call
`process_segments` once from Python with all of them and `n_jobs=4` (see the
[getting started](getting-started.md#many-files-at-once)).

## Long audio

A segment longer than `duration_max` is decoded on its own, unpadded, so it adds no padding to the
other segments. Raising `duration_max` does: every segment in the batched path is padded to it.

The Viterbi runs on the CPU, so a long segment needs RAM more than GPU memory. Its three
backpointer tables take one byte each per (frame, position), where the positions are the phones
plus the optional silences. They grow with frames x positions: twice the audio with twice the text
needs about four times as much. In a batch, the frames are those of its longest segment, without
the padding.

So a segment up to `long_window_s` (300 s by default, in `decoder=`) is decoded in one pass, and a
longer one in windows of at most 300 s (`segmental/longform.py`):

1. The network, the class prior and the energy and voicing terms run once over the whole segment.
   Only the Viterbi is windowed, on slices of the same scores.
2. A window starts at 60 s. It is decoded with more text than it should need, and the path may
   end at any word end.
3. The window is cut in the last pause between two words that is at least 0.5 s long, at least
   10 s before the window's end, and whose 10 phones on each side have a mean peak posterior of
   at least `break_conf` (0.558 for the CUPE-3 models, 0.281 for the mbfa models). The next
   window starts inside that pause, so no phone is decoded twice or dropped.
4. No such pause: the window grows by half, up to 300 s. At 300 s it is cut in the longest pause
   that passes half of `break_conf`, else in the longest pause between words.
5. Once the rest of the text fits, the last window is decoded as one pass would. If more than
   300 s of audio is left, the text gets a 300 s stretch and the rest is trailing silence.

Only audio and plain text are used. The output has the same entries as one pass; a cut falls inside
a SIL entry. On 7 YouTube clips of 5-35 minutes and on Buckeye, no recording lost more than 1 point
of words against one pass, and most were identical.

Peak RAM of the whole process, with the network on the CPU (`device="cpu"`):

| segment | CUPE-3-en | mbfa-latin |
|---|---|---|
| 300 s | 2.1 GB | 3.7 GB |
| 10 min | 2.2 GB | 3.6 GB |
| 20 min | 2.7 GB | 4.7 GB |
| 35 min | 4.2 GB | 6.4 GB |

Above 300 s what still grows is everything kept per frame for the whole segment (posteriors,
emissions, energy and voicing), not the Viterbi: about 0.1 GB a minute with mbfa-latin. So a
segment of an hour or more may still not fit in 8 GB; cut such recordings at pauses.

`decoder={"long_window_s": None}` decodes every segment in one pass, as 2.1 did; its RAM then grows
with the square of the length (11.9 GB for a 20 min segment with CUPE-3-en, network on a GPU).

The chunked walk that used to handle segments over `segment_max_seconds` was removed in 2.2 because
it lost the alignment on long recordings (see the [CHANGELOG](../CHANGELOG.md)).

## Models on disk and downloads

`hub.resolve_model(name)` looks in this order:

1. `$BFA_MODEL_DIR/<name>/` (`config.json` + `model.safetensors`)
2. `./models/<name>/`
3. the huggingface_hub cache (`~/.cache/huggingface`, moved with `$HF_HOME`), with no network call
4. `huggingface.co/Tabahi/<name>`, downloading those two files only (~55 MB)

The G2P models are [Tabahi/ZerZabar](https://huggingface.co/Tabahi/ZerZabar)'s. ZerZabar downloads
each one (3-100 MB, its dictionary included) the first time std text in one of its languages is
phonemized, into the same cache. They are not pinned: ZerZabar loads the newest (`main`), and
when the Hub is reachable a model updated there replaces the cached one. `g2p_model_dir=` /
`$ZERZABAR_MODELS` use a local folder of models, `g2p_revision=` / `$ZERZABAR_REVISION` another
release. One G2P instance is shared per (release, device, cache size). Each `process_segments` call
reads all of its segments' new words together first, in batches.

A repository updated on the Hub is **not** picked up by a machine that already has it cached.
Delete it from the cache to refresh. The exception is a cached `mbfa-latin` or `mbfa-abjad` of
BFA 2.2 (`hub.REPLACED`): 2.3 downloads those two again, once, and offline uses the old copy with a warning.

## Testing

```bash
python -m pytest tests/ -rs                 # the suite; -rs shows why anything was skipped
python -m pytest tests/test_std.py          # std / p4mbfa, no downloads (random-weight model)
python tests/test_buckeye.py --n 40 --seed 0                       # quick decoder experiment
python tests/test_buckeye.py --n 40 --cfg '{"boundary_bonus_weight": 0}'
```

| file | covers | needs |
|---|---|---|
| `test_core.py` | end-to-end alignment, output structure, TextGrid, embeddings | released models (downloads on first run) |
| `test_std.py` | std phonemizer, inventory check, release/checkpoint loading, full pipeline | nothing: builds a random-weight p4mbfa model |
| `test_zerzabar.py` | the frozen token tables, and the real G2P models: words, pins, every language | the G2P models; skips those not cached, downloads all with `BFA_TEST_G2P=all` |
| `test_vad.py` | the energy VAD | nothing |
| `test_cli.py` | `balign` flags, preset resolution, end-to-end CLI | released models |
| `test_eval_labels.py` | TIMIT/Buckeye label → std token tables | nothing |
| `test_buckeye.py` | not a pytest file: boundary F1 on random Buckeye segments | the Buckeye corpus (`--clip`, `--corrupt` for noisy transcripts) |

Pitfalls:

- Run from the repository root with `PYTHONPATH=.` (or an editable install,
  `pip install -e .`). A non-editable install in site-packages shadows the checkout, and
  goes stale between installs.
- `test_cli.py` runs the `balign` on your `PATH` when there is one, and **skips** (it does not fail) when a
  CLI run fails. After touching the CLI, also run
  `python -m bournemouth_aligner.cli examples/samples/audio/109867__timkahn__butterfly.wav "butterfly" --mel-path /tmp/m.png`.
- After removing a name, grep for the bare variable too: a dangling reference in a rarely-run
  path (plotting, CLI options) will not show up in the main tests.
- Scores depend on batch composition (the decoder's class prior is per batch). Compare decoder
  changes on the same files with the same `batch_size`.
- `python bournemouth_aligner/p4mbfa/model.py` (and `p3cupe/model.py`) runs the geometry self-test.

For accuracy, use the full harness in [`evaluation/`](evaluation-methods.md). The current numbers
are in [evaluation.md](evaluation.md).

## Extending BFA

### A new model for an existing language group

1. Train and export it in [bfa_models](https://github.com/tabahi/bfa_models)
   (`p4mbfa/export_hf.py export`). The release must carry the token list of the pinned
   ZerZabar (`g2p.lang_group_inventory`, fingerprint `9438371ed6dd`).
2. Test it with `BFA(ckpt_path="<release dir>", lang="...")` and score it with `evaluation/`: add it
   to `models:` in `evaluate.yaml` as a `ckpt_path` entry.
3. To make it a preset, publish it under `Tabahi/` and change the name in `presets.py`.

### A new language group

The token list and the language membership already exist in ZerZabar. Train a model with
the group's yaml in `bfa_models/p4mbfa/`, add `"<group>": "<the published repo name>"` to
`presets.P4MBFA_MODELS`, and add the group to [language-support.md](language-support.md).
Nothing in `core.py` changes. If the group needs a word segmenter, it belongs in
ZerZabar's `word_segmentation.py`. Add the package as an extra in `pyproject.toml`.

### Upgrading ZerZabar

```bash
python tools/upgrade_zerzabar.py                       # the newest release on PyPI
python tools/upgrade_zerzabar.py --source ../ZerZabar  # try a checkout before it is released
```

It installs the release, moves the pin (`pyproject.toml` / `requirements.txt`), downloads every G2P
model and runs all tests. If any fail, the pin and the old library are put back. Otherwise review
`git diff` and commit it.

The models are not pinned: every install loads the newest on the Hub's `main`, so a model updated
there reaches users without a BFA release, and without a test run. Run `pytest tests/test_zerzabar.py`
after uploading models. Models a released library cannot load must not go to `main`.

`tests/test_zerzabar.py` is what a release has to pass. Its token tables are frozen: if they fail, fix
ZerZabar, not the test. Every released mbfa model decodes exactly those lists. The tests check what
the G2P says, not how well it aligns, so after a larger G2P change also run `evaluation/`.

If `tests/test_guides.py` fails after an upgrade, a token list changed: refresh the web interface's phoneme guides from a
ZerZabar checkout.

```bash
python scripts/build_phoneme_guides.py --fleurs tmp/fleurs --download --json <BFA>/web_interface/static/guides
```

### A decoder change

Make it in the training repository's `loss.py` first, then port it to
`segmental/aligner.py`. Read any new setting from `config.json` `decoder` (add it to
`DECODER_KEYS`). Measure it with `tests/test_buckeye.py` on a fixed seed, then with the full harness.
The decoder's Python loop runs once per frame, so a change that slows it is felt on every call.

### A new phoneme set

Implement a phonemizer with `phonemize_sentence(text)` and `set_backend(language)` that returns
the keys listed in `phonemizers/base.py`, plus an `Inventory` for its label space. Then register it in
`phonemizers/__init__.py:make_phonemizer`, and add it to `presets.PHONEME_SETS` / `FAMILY_OF_SET`.

## Not ported to v2

- **ONNX / C++** (`bournemouth_aligner/cpp_onnx/`): this still targets the v1 model and its
  `extract_timestamps_from_segment_simplified` pipeline. Neither exists in v2.
- **Non-forced alignment** (`enforce_all_targets=False` in v1, which could skip words missing from the
  audio): this has no counterpart in the segmental decoder. v2 always aligns every phone, and reports
  doubtful segments through `coverage_analysis["bad_alignment"]`.
