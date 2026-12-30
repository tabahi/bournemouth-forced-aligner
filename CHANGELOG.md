# Changelog

## [2.3.0] - 2026-12-30

### Changed

- The std set's G2P is now the [ZerZabar](https://github.com/tabahi/zerzabar) library
  (`zerzabar>=0.1.8`), a pip dependency, in place of the bundled `standard_g2p` and the 1.2 GB
  CharsiuG2P model. Words are looked up in a pronunciation dictionary first, and a small neural
  model reads the rest. There is one G2P model per language group (3-100 MB, dictionary
  included), downloaded the first time one of its languages is used.
  - Many words get better phonemes ("the", "have", "said", "through"), so alignments differ from
    2.2. On English this alone raised the boundary F1 @25 of 2.2's mbfa-latin by 0.3 points on both
    TIMIT and Buckeye ([evaluation](docs/evaluation.md)).
  - Numbers, percentages and ordinals are read out, and English acronyms are spelled. A number
    stays one word in the output.
  - Quote marks around a word are no longer read as part of it.
  - One-letter Slavic prepositions take the voicing of the next word (Russian "к дому" `ɡ`,
    "в школе" `f`), but not across a pause.
  - Romanian and Kurdish are read by ZerZabar's fallback model.
  - Output words keep the case of the transcript (`The`, not `the`).
  - `en-GB` is read with US pronunciations: ZerZabar has no British dictionary. No data available with compatible licenses.
- `mbfa-latin` is a new model, trained on the same 36 languages from the trunk of `mbfa-fallback`. F1 @25
  goes from 74.4 to 75.8 on TIMIT and from 71.5 to 72.2 on Buckeye.
  On the word starts of WildPhonemes it scores lower than the old model: by 4.5 points in Spanish, 4.1 in French and 2.9 in
  English. That reference started partly from the old model's alignments, which may explain
  some of it ([evaluation](docs/evaluation.md)).
- English (`en-us`, `en-GB`) is aligned with the new `mbfa-english` by default; every other latin-script language still
  with `mbfa-latin`. F1 @25 on TIMIT is 78.0, against 75.8 with `mbfa-latin`, and on Buckeye 75.4 against 72.2. On the English word
  starts of WildPhonemes the two are level: 74.0% and 73.1% within 25 ms, difference +1.0 (−1.2 to +3.1).
  `model_name="mbfa-latin"` keeps the old choice. An aligner made for English needs `load_model(preset="fr")` to switch to
  French; `phonemizer.set_backend("fr")` would keep the English-only model.
- `mbfa-abjad` is a new model with 93 tokens (new: `ɽ`, `ĩ`, `ũ`). BFA 2.2 refuses it: upgrade. It was
  trained on Pashto in place of Central Kurdish, so Kurdish is now aligned without having been
  trained on.
- `mbfa-latin` and `mbfa-abjad` keep their names, so a machine that ran 2.2 has the old ones in its
  Hugging Face cache. BFA downloads these two again, once. Offline it warns: the old `mbfa-latin`
  still works, the old `mbfa-abjad` is refused.
- `g2p_model_dir` is now a local folder of ZerZabar models. `$BFA_G2P_DIR` is gone (an error says so);
  use `$ZERZABAR_MODELS`.
- `transformers` is only installed with the `[web]` extra, for Whisper. torch 2.1 or newer is needed.
- The decoder's search is about 1.9× as fast as in 2.2, and filling pauses no longer converts the whole recording for every
  segment. With a GPU, 10 Buckeye interviews take 47 s, against 76 s with the old code (`CUPE-3-en`, `duration_max=10`,
  `n_jobs=1`). The alignments are the same.
  
### Added
- Pins, your own pronunciations: `BFA(pins=...)`, `aligner.pin(word, ipa)`, `aligner.unpin(word)`,
  `balign --pins FILE`.
- `lang="rare"` (or `"unknown"`) for any language BFA has no code for, from IPA or from the G2P's guess
  at the spelling. mbfa-fallback aligns it, or the model you name:
  `BFA(lang="rare", model_name="mbfa-abjad")`.
- `mbfa-fallback`, one model for every language, trained on 63 of them. It is the model of
  `lang="rare"`; any other language takes it by name (`model_name="mbfa-fallback"`).
- `mbfa-english`, trained on 9.1 h of English LibriTTS alone: the default for English.
- `mbfa-urdu` (`mbfa-abjad` fine-tuned on Urdu, no better than it so far), by name only.
- Pashto (`ps`), aligned with `mbfa-abjad`, which was trained on it. Its alignments have not been scored.
- `use_dictionary=False` (`--no-dictionary`), `g2p_rules=False` (`--no-g2p-rules`) and `g2p_revision=`
  (`--g2p-revision`). The G2P models are not pinned: the newest on the Hub are used, unless
  `g2p_revision` names a tag or commit.
- `ipa_source` on every std segment: where each word's pronunciation came from.
- Heteronyms, in any language whose G2P lists them: the segment is aligned with each reading and the
  one the audio fits best is kept (English, French, Russian, Mandarin, Urdu; `choose_readings`, on by default; `--first-reading` turns it off).
  A reading ZerZabar takes from the words around it (`by: context`) is kept as it is.
  The segment's `heteronyms` says which. On TIMIT with ZerZabar 0.1.4: 85% right (mbfa-latin), against 84% for ZerZabar's reading
  alone.
- `segmental.viterbi_align(return_score=True)` and a `score` per clip from `align_batch`: the best
  path's total score.
- ZerZabar's markup in a std transcript: `record^2`, `[[ipa]]`, `b!ook`, `sea~`, `ma=214`. The output
  labels the word without its marks.
- `tools/upgrade_zerzabar.py` moves BFA to another ZerZabar release and keeps it only if all tests
  pass.

- Evaluation on [WildPhonemes](https://doi.org/10.5281/zenodo.24484757), word edges in 14 languages:
  `evaluation/wildphonemes.py`, scores in [evaluation](docs/evaluation.md).
- TIMIT and Buckeye scores of `mbfa-english`, the new `mbfa-latin` and `mbfa-fallback`, and the timings of 2.3.0 beside those of
  2.0.1: with a GPU 2.3.0 takes 1.0-1.2× as long, 1.1-1.7× with `n_jobs=4`, on a CPU about the same ([evaluation](docs/evaluation.md#cost)). The
  corrupted-transcript test and the plots are no longer on that page.

- Docs: the language support page is much shorter and refers to ZerZabar's documentation for how words are read. The phoneme
  guides and the tone guide moved to [ZerZabar](https://github.com/tabahi/zerzabar/tree/main/docs/phoneme-guides); the old
  addresses redirect there. ZerZabar also generates them, and the copy in the web interface. The copy is up to date with ZerZabar
  0.1.8 and now covers Pashto.

### Fixed
- std: a phoneme aligned as two tokens (`ɔ͡ɪ` as `ɔ ɪ`) had its label written twice in the output. The
  second entry's `ipa_label` is now `-`, as in ph66, and the TextGrid's phonemes tier shows one
  interval, in both phoneme sets.
- `balign` no longer stops with an encoding error where the terminal cannot show a character (IPA on
  Windows): it prints an escape such as `\u0254` instead. The output files are not affected.
- SRT-style JSON transcripts are read, and the JSON output written, as UTF-8 on every system. On
  Windows the system code page was used, which garbled IPA or failed.

## [2.2.1] - 2026-12-16

### Added
- IPA input: a transcription already in IPA is aligned as written, with no G2P or espeak-ng,
  in both phoneme sets. Use it for fieldwork transcriptions and for languages BFA has no G2P
  for: the language then only picks the model.
  - `balign ... --ipa` for a quoted sentence, an SRT-style JSON or a TextGrid;
    `aligner.phonemize_ipa(ipa)`; an `ipa` key on a segment for `process_segments`;
    `ipa=True` on `process_sentence`, `process_srt_file` and `process_textgrid_file`.
  - Words are separated by spaces. `|`, `‖` and `<SIL>` mark pauses, and `.` (a syllable
    break) is ignored. In std, stress, length and tone marks are read into their own layers.
    ph66 maps each phone the way it maps espeak-ng's phones.
  - A phoneme that cannot be aligned as written gets a warning: one outside the inventory, or
    (std) one the language group's model has no token for.
- TextGrid transcripts: `balign audio.wav transcript.TextGrid [--tier NAME]`, and
  `process_textgrid_file` / `textgrid_segments` in Python. Each labelled interval of the tier
  is one segment. The output TextGrid has the phonemes and words tiers, then the input tier
  unchanged. The reader takes Praat's long and short text formats in UTF-8 or UTF-16, with no
  new dependency.
- Docs: [gold inventory](https://github.com/tabahi/zerzabar/blob/main/docs/phoneme-guides/tokens-by-group.md) lists all 270 tokens, which
  language group's model has each, and how other IPA spellings are mapped onto them
  (generated by ZerZabar's `scripts/build_tokens_by_group.py`).

### Fixed
- `convert_to_textgrid` (and `balign --textgrid`) wrote only the first segment of a
  multi-segment result. It now writes every segment, fills the gaps with empty intervals so
  Praat reads the tiers, and escapes `"` in labels.
- Fixed inserted Silences (SIL) in place of punctuations in non-latin languages.
  - std set: `punctuation_sil` now writes a SIL at the pause marks of Arabic script (، ؛ ؟ ۔),
    Devanagari and other Brahmic scripts (। ॥), Ethiopic (። ፣ ፤ ፥ ፦ ፧), Armenian (։ ՝) and
    the Greek question mark (U+037E). They were dropped silently, with no pause written.
  - Not pauses: the Arabic decimal and thousands separators ٫ ٬ and the Ethiopic word
    separator ፡.

## [2.2.0] - 2026-12-09

### Removed
- **The chunked walk for long segments**, replaced by the windows below. On four Buckeye recordings (522-585 s of joined segments) the walk put 42% (CUPE-3-en)
  and 35% (mbfa-latin) of phones in their own segment, against 99.99% and 99.84% for one pass.
  Segments up to 300 s, which v2.1 already decoded in one pass by default, are not affected.
  Longer segments are decoded in windows of at most 300 s (see Added).
  - `BFA` arguments `segment_max_seconds`, `chunk_audio`, `chunk_seconds`, `chunk_max_phonemes`,
    `chunk_phonemes_per_second` and `chunk_vad`: passing one now raises `TypeError`.
  - `BFA.set_chunking()`, `BFA.align_segment_chunked()` and the module
    `bournemouth_aligner.chunking`.
  - `balign` options `--segment-max-seconds`, `--chunk-audio/--no-chunk-audio`,
    `--chunk-seconds`, `--chunk-max-phonemes`, `--chunk-pps` and `--chunk-vad/--no-chunk-vad`.
  - Evaluation yaml keys `chunk_audio` and `segment_max_seconds`, now rejected as unknown. Run
    names are unchanged.

### Added
- **Long segments are decoded in windows of at most 300 s**, so one recording of any length
  fits on a machine with 8 GB of RAM. A segment up to 300 s is decoded in one pass, as before,
  with unchanged output. A longer one is cut only in a silence between two words whose
  neighbouring phones the model is confident about; at the limit with no such silence, in the
  longest silence it has. The text never needs timestamps or marked pauses: audio and plain
  text are enough. The output looks like one pass's (a cut falls inside a SIL entry).
  - On 7 YouTube clips of 5-35 min and on Buckeye, no recording lost more than 1 point of words
    against one pass (most were identical). Peak RAM with
    the network on the CPU, 35 min in one segment: 4.2 GB (CUPE-3-en), 6.4 GB (mbfa-latin); v2.1
    needed 11.9 GB for 20 min with CUPE-3-en even with the network on a GPU.
  - Settings, in `decoder=`: `long_window_s` (default 300; None decodes every segment in one
    pass) and `break_conf` (the confidence a cut needs: 0.558 for the CUPE-3 models, 0.281 for
    the mbfa models). The code is `segmental/longform.py`; `viterbi_align` takes `end_ok`.

- **A VAD in the decoder** (`bournemouth_aligner.huffvad`): a small frame classifier for speech,
  silence, breath and other noise, shipped with the package (0.5 MB, about 0.5 s per minute of
  audio on the CPU). On by default; switched with `BFA(vad=, vad_noise=, vad_trails=,
  vad_breath=)`, `set_vad()` or `balign --no-vad / --vad-breath`, strengths in `decoder=`:
  - `vad_noise_weight` (2.0), `vad_noise_threshold` (0.0): the text's phones are penalised on
    frames the VAD calls non-speech, so a click or a breath no longer pulls a phone onto it.
  - `vad_trail_ms` (500), `vad_trail_threshold` (2.0): after decoding, a phone that ends at a
    pause grows over the speech the VAD hears right after it, when that speech stops inside the
    pause or at the segment's end. Onsets never move.
  - `vad_breath=True` (off by default), with `vad_breath_prob` (0.7), `vad_breath_min_ms` (200): `breath` entries in
    pauses, cut out of the inserted SIL / noise entries.
  - Onset
    F1 at 20 ms within half a point of the VAD off in all 20 cells (2 models x 5 conditions x 2
    splits), fewer phones over the reference silences, and phone ends before a pause closer to
    the reference on clean audio. `vad=False` turns it off; the VAD is then not run.
  - With the VAD on, `fill_nonspeech` keeps a gap too short to count as a pause (under 40 ms, or a
    stop's closure under 120 ms) as SIL when the VAD calls it non-speech, instead of covering it
    with the phone next to it: less phone time over real silences (up to 5 points on Buckeye), onsets unchanged. The 2.1 decoder terms (energy, voicing, filler) stay on: with the
    VAD they still help.
- **The web interface uses the VAD.** Three switches in the top bar (noise, trails, breath, with the
  library's defaults) apply to Align and Align word. A strip under the spectrogram shows what
  the VAD hears (speech, breath, other noise). `breath` entries get their own tint and their
  confidence from the VAD. A pause entry can be marked as breath by hand.

### Changed
- **Less RAM before the decoder on long segments, identical output.** The voicing term
  (`frame_voicing`) built every analysis frame at once, about 3.5 MB per second of audio (4.2 GB
  at 20 min); it now takes 30 s at a time.
- **Long segments need much less RAM, with identical output.** Reading the onsets off the Viterbi
  path (`path_to_onsets`) compared every frame with every position, which set the peak on long
  segments. It now counts the frames on each position. Peak RAM with CUPE-3-en fell from 10.2 to
  4.5 GB on a 585 s segment, and on a 770 s one from 14.0 to 5.8 GB (15.1 to 6.8 GB with
  mbfa-latin). With `n_jobs=1` this step also grew with `duration_max`, even for short segments.
  All 1,158,258 phone, silence and noise entries in 246 Buckeye runs are unchanged. The Viterbi's
  own tables still grow with frames x positions.
- The energy VAD behind `BFA.detect_speech_segments()` moved to `bournemouth_aligner.vad`,
  unchanged. The aligner itself does not use it.

### Fixed
- **Contractions are phonemized whole with the ph66 models** (CUPE-3-en and the other CUPE-3
  models). The word splitter cut words at the apostrophe, and espeak read each piece alone, so a
  lone letter became its name: "don't" was `d oʊ n t iː`, "it's" `ɪ t ɛ s`, "you're" `j uː ɹ iː`,
  two phones nobody said. An apostrophe between letters (' or ’) now stays inside the word. The
  std models (mbfa-*) already kept contractions whole.

## [2.1.0] - 2026-11-23

### Changed
- **Python 3.10 or newer is required**, which the `matplotlib>=3.10` dependency already needed.
- **Pauses between words are found without punctuation.** The decoder may now place a SIL at
  every word boundary (`decoder={"word_sil": True}`, the default), with a soft minimum length of
  4 frames so a 1-2 frame dip does not split a word pair. Before, a pause the text did not mark
  was absorbed into the phone next to it.
- **Breath, lip and tongue noise no longer pulls phones away from the speech.** The onset bonus
  is capped (`boundary_bonus_cap=2.0`, in z units), SIL gets no onset bonus (`sil_bonus=False`),
  and the emissions are shaped from the audio: phones far below the clip's speech level are
  penalised (`energy_weight`, sonorants under -25 dB, fricatives under -40 dB, stops never),
  sonorants without periodicity are penalised (`voicing_weight`), and SIL is kept within 3 nats
  of the best class on very quiet frames (`filler_penalty`). An uncapped noise onset used to be
  worth ~100 nats at one frame, more than stretching the first phone over the noise cost.
- **Output covers the whole segment.** Gaps the text does not cover (clip edges, word-boundary
  pauses) are filled with `SIL` and `noise` entries labelled from the audio's energy (new
  module `bournemouth_aligner/nonspeech.py`). They are marked like the review UI marks them:
  `inserted: true`, `auto: "nonspeech"`, `target_seq_idx: -1`, `index: -1`,
  `confidence` = the peak SIL posterior over the entry, and belong to no word. Gaps under 40 ms go to the neighbouring phone; a
  gap under 120 ms next to a stop becomes that stop's closure. `fill_nonspeech=False` turns
  this off. The model's own `noise` class is not used: no released model was trained on noise.
- These are the new defaults for every model. The 2.0.2 decoder is
  `BFA(..., decoder={"boundary_bonus_cap": None, "word_sil": False, "sil_bonus": True,
  "energy_weight": 0, "filler_penalty": None, "voicing_weight": 0}, fill_nonspeech=False)`;
  with those settings 2.1.0 gives the same timestamps as 2.0.2.
- On the hand-reviewed Common Voice en clips (95 clips, bad microphones, breath and clicks at the
  edges), mean error of the first word's start: 171 ms → 67 ms (errors over 200 ms: 18 → 8);
  inner word edges off by more than 200 ms: 84 → 29; pauses of 60 ms or more found: 0/75 →
  64/75; hand-marked noise covered by phones: 72% → 17%.
- Onset F1 at 25 ms also improves on the benchmarks (2.0.2 decoder → 2.1.0 defaults):
  TIMIT (1000 files) mbfa-latin 72.44 → 73.26, CUPE-3-en 76.72 → 77.99; Buckeye (10 files)
  mbfa-latin 69.74 → 72.38, CUPE-3-en 75.19 → 77.33. Inserted SIL/noise entries are not scored.
- **`segment_max_seconds` default raised from 120 s to 600 s** (`BFA`, `balign
  --segment-max-seconds`): recordings up to 10 minutes are now aligned in one pass instead of
  by the chunked walk. The walk drifts on real long recordings: on a 10 min L2-ARCTIC speaker
  (150 read sentences back to back) and a 10 min Buckeye interview it ran ahead of the audio
  and used up the transcript with 20-25% of the audio left, so only 0-9% of phones landed in
  their own sentence. One pass placed 86-100% there. Its onset accuracy (F1 at 25 ms) is 3-5
  points below aligning each sentence separately on the read speech, and 7-13 points below on
  the interview, whose untranscribed stretches (interviewer, laughter) were muted for the
  test. Cost of one pass over 10 minutes: about a minute on a GPU or 8 CPU threads, and ~7 GB
  of peak memory. Lower `segment_max_seconds` if memory is tight.
- **Chinese unaspirated onsets are their own phonemes, and `mbfa-cjk` is retrained on them.**
  Mandarin and Cantonese onsets written b d g z j zh in pinyin are now `b d ɡ d͡z d͡ʑ d͡ʐ`
  instead of `p t k`, `t s`, `t ɕ`, `ʈ ʂ`, so they no longer share a class with Cantonese's
  unreleased final stops. The cjk token list grows from 48 to 54, and this version refuses the
  earlier 48-token `mbfa-cjk`. BFA does not replace a model it already has, so a machine that
  downloaded it must delete `~/.cache/huggingface/hub/models--Tabahi--mbfa-cjk` once.
- **Russian `к` as a word** is read `k`, or `ɡ` before a voiced obstruent, instead of being
  spelled out as "километр".

### Added
- `BFA(decoder={...})` overrides any decoder setting (unknown keys raise), and
  `BFA(fill_nonspeech=...)`. See "Pauses and non-speech" in the developer guide.
- Web interface: inserted SIL/noise entries show "inserted, no word" and no confidence bar;
  the word menu has a "no word" choice.
- Evaluation: experiments take a `decoder:` key; 2.1 run names carry `v21` and the decoder
  settings; scoring skips inserted entries.

### Known issues
- Short first words ("a", "the") can still be placed on a loud breath or lip burst that is
  followed by a real silence before the speech starts.
- The chunked walk has no word-boundary SILs.
- The chunked walk (`chunk_audio`, segments longer than `segment_max_seconds`) still drifts as
  above and will be fixed in a later release. For recordings over 10 minutes, cut the audio
  and transcript at pauses into pieces under 10 minutes, or raise `segment_max_seconds` if
  memory allows.

## [2.0.2] - 2026-11-05

### Changed
- **Documentation site** at <https://speech-industry.github.io/bournemouth-forced-aligner/>, built from
  `docs/` with MkDocs Material. The developer guide is now `docs/developer-guide.md`, and the web
  interface guide, the evaluation methods and the phoneme guides moved into `docs/` too.
- **`punctuation_sil` is on by default** (`BFA`, `StdPhonemizer`, `balign --punctuation-sil`): a SIL
  is written at pause punctuation, so a pause is no longer swallowed by the phone next to it (in
  one test clip a 0.6 s pause after a full stop had become a 565 ms /p/). The aligner skips a SIL
  the speaker did not make. `punctuation_sil=False` gives the old behaviour, which the paper's
  benchmarks used.

### Added
- Results now record the audio they came from: an `audio_file` key (base name only) in the
  output header, set by `process_srt_file`, by the CLI, and by `process_sentence(...,
  audio_file=...)`. Results from `process_segments` and `process_sentences_batch` do not have it.
- **`balign --web`**: a local web interface to align, transcribe (Whisper, through
  transformers) and hand-correct phoneme timestamps in the browser. Needs
  `pip install "bournemouth-forced-aligner[web]"`. See [docs/web-interface.md](docs/web-interface.md).
  It has a **Uniform seed** mode for building reference data that favours no aligner (word
  boundaries moved a random 20–40 ms, phonemes spread evenly in each word, seed saved in the
  `.vs.json`), tooltips on every control, and a phoneme and tone guide
  ([phoneme guides](https://github.com/tabahi/zerzabar/tree/main/docs/phoneme-guides)).
  Also: **Align word** (BFA on one word alone, its labels kept), slowed playback with the pitch
  kept (WSOLA), and **SIL at pauses** (`punctuation_sil` on for the web interface's alignments).
- `BFA.frame_posteriors(audio_wav, start_sec, end_sec)`: the model's per-frame phoneme (and
  tone) probabilities over a span, without aligning. The peak over a phone's frames is its
  `confidence`.

## [2.0.1] - 2026-10-29

### Added
- **`n_jobs`** constructor argument: above 1, `process_segments` (and `process_srt_file`,
  `process_sentences_batch`) runs each batch's alignment search in worker processes while the
  network handles the next batch. The output is identical to `n_jobs=1`. With a GPU, 10 Buckeye
  interviews align 2.4× faster at `n_jobs=4`; on a CPU it changes little. Scripts that set it
  need `if __name__ == "__main__":`. `close()` stops the workers.
- Timings for v2.0.1 against MFA 3.4.3 in [docs/evaluation.md](docs/evaluation.md#cost).

### Changed
- **Faster G2P for the std set.** Each `process_segments` call runs all of its new words through
  the G2P model together (up to 128 words per batch) instead of once per sentence: 4-21× less
  G2P time, identical phonemes.
- **Decoder defaults** (`presets.DECODER_DEFAULTS`), from a decode-time sweep on TIMIT and
  Buckeye: onset bonus `boundary_bonus_weight` 15 (was 30) and contrast window 33 frames (was
  17), the same for every model. 15 is chosen for conversational speech. The model files are
  unchanged; pass `boundary_bonus_weight=30, boundary_contrast_frames=17` for the 2.0.0
  behaviour.
- README rewritten as a getting-started guide.

### Added
- **Five more language groups**: `mbfa-vietnamese` (vi), `mbfa-thai` (th), `mbfa-abjad` (ar, ckb, fa,
  sd, ur; also aligns ug, syc), `mbfa-brahmic` (hi, or, ta; also aligns sa) and
  `mbfa-other-alphabetic` (am, el, hy, ka, ko; also aligns grc). The std set now covers 82
  languages in 9 groups. Thai needs `pip install "bournemouth-forced-aligner[th]"`.
- `mbfa-latin-noEnglish`, selectable by name: the `mbfa-latin` recipe trained without English.
- `boundary_contrast_frames` argument and `--boundary-contrast-frames` CLI option.

### Fixed
- `balign --version` reported 2.0.0.
- `examples/run_simplipied_pipeline.py` read the wrong fields of the timestamp tuples, and
  `examples/read_embeddings.py` needed a file that no example wrote.
- The sample outputs in `examples/samples/` were still in the 1.x format.

## [2.0.0] - 2026-10-15

**Not compatible with 1.x.** New acoustic models and a different alignment method. v1
checkpoints do not load, and the output format and constructor arguments have changed. Details are in
[docs/](docs/developer-guide.md).

### Added
- **`std` phoneme set, now the default.** It phonemizes with a ByT5 G2P (vendored standard_g2p) and aligns with
  p4mbfa models, one per language group: `mbfa-latin`, `mbfa-latin-benchmark`,
  `mbfa-cyrillic`, `mbfa-cjk`, `mbfa-japanese`. It covers 63 languages, including Mandarin, Cantonese and
  Japanese, with per-phone tone, stress and length.
- **New ph66 models**: `CUPE-3-en`, `CUPE-3-en-base`, `CUPE-3-mls7`.
- Models download from the Hugging Face Hub (`Tabahi/`), cache first. Local models load with
  `ckpt_path=`, `$BFA_MODEL_DIR` or `./models/`.
- New arguments: `phoneme_set`, `ckpt_path`, `g2p_model_dir`, `g2p_device`, `g2p_cache_size`,
  `punctuation_sil`, `boundary_bonus_weight`, `sub_frame_onsets`, `min_phone_frames`,
  `soft_phone_frames`, `low_confidence_level`.
- Install extras: `[ja]`, `[yue]`, `[th]` (word segmenters), `[ph66]` (espeak-ng), `[audio]`
  (formats other than WAV/FLAC/OGG/MP3).
- An evaluation harness (`evaluation/`, configured by `evaluate.yaml`), with MFA as a baseline. Full TIMIT
  and Buckeye results are in [docs/evaluation.md](docs/evaluation.md).
- Documentation in `docs/`.

### Changed
- Acoustic models with no CTC and no blank class, at 5 ms frames (was 13.125 ms). A boundary is read where two
  phone posteriors cross, interpolated between frames.
- One decoder: a segmental Viterbi, the same one that built the models' training targets.
- Decoder settings default to the values each model was published with.
- Results carry a `phoneme_set` / `lang` header. std segments use `local_ph` / `gold_phg` and
  add `tone`, `stress`, `length`.
- `confidence` is the peak posterior inside each phone. Its scale differs per model, so
  `low_confidence_level` defaults to each model family's own level.
- Audio is read with soundfile, so WAV, FLAC, OGG and MP3 need no FFmpeg and no matching torchcodec build.
- Long audio is decoded in one pass up to 120 s (`segment_max_seconds`, renamed from
  `segmental_max_seconds`), and chunked beyond that.
- `warn_level=0` prints nothing, downloads included.

### Removed
- v1 models (model2i, model3a) and the CTC decoder.
- Arguments `mapper`, `cupe_ckpt_path`, `decoder`, `silence_anchors`, `boost_targets`,
  `enforce_minimum`, `enforce_all_targets`, `ensure_completeness`, `ignore_noise`,
  `extend_soft_boundaries`, `boundary_softness`, `boundary_snap_*`.
- `is_estimated` in the output, `extract_timestamps_from_segment_simplified()`, and `set_boundary_snap()`.
- Non-forced alignment. Every phone of the transcript is placed, and doubtful segments are
  flagged in `coverage_analysis["bad_alignment"]`.

### Fixed
- Word timestamps are matched to phones by `target_seq_idx`, so a skipped pause no longer shifts the words after it.
- One segment whose text cannot fit its audio no longer fails the whole batch.
- The long-audio chunker no longer runs ahead of the audio.
- The first alignment no longer stalls for tens of seconds on many-core machines.
- `load_model(preset=...)` switches the language too.

## [1.2.0] - never released

Development of the segmental decoder on the v1 models. That work became the basis of 2.0.0.

## [1.1.5] - 2026-06-05
- Default `boundary_softness=3` is changed from 7 to 3 because at 3 it performs the best on TIMIT and buckeye dataset. 
- Added warnings and parameter `self.warn_level` for verbose level. Use `BFA.warn_level=3` for high verbosity.
- Fixed small segments alignment. Previously one-word or half-words ("umm or oh") raised error of not enough phonemes for the given duration. That is patched up here: https://github.com/speech-industry/bournemouth-forced-aligner/commit/e58757b5ff9c3cb71303067a8050b06d01f80097#diff-c530cc1a536c371d38e233b3192f5f7935f97342d6460e039edc8107fbdf0348



## [1.1.4] - 2026-02-28
- `batch_size=16` parameter in `process_srt_file()` and `process_segments()`. Reduce it to prevent out-of-memory errors when processing large audio segments.

## [1.1.3] - 2026-02-28
- Fixed the bug: The viterbi algorithm didn't really do "forced" alignment before since v1.1.0. Now it does as long as `enforce_all_targets=True` is set.
- Added another layer for completeness. `ensure_completeness=True` (default: False). This is a post-processing hack for completeness. It tries to insert missing phonemes in their most likely positions based on the surrounding aligned phonemes and the original target sequence.
- [torchcodec](https://github.com/meta-pytorch/torchcodec) dependency.  

## [1.1.2] - 2026-02-23
- Added `load_model()` so that the models can be loaded after `__init__`, while the class `BFA(lang ='en-us') can be initialized without specifying a model.`
- Added more CLI functionality. Direct text input. Generate mel-spectrum directly from blaign cli command.
- Readme reorganization.
- ONNX porting still in progress.

## [1.1.0] - 2026-02-13

This version breaks compatibility with the previous versions (<=0.1.7)

### Changed
- `silence_anchors` now works correctly. It detects silence regions in the audio and matches them to SIL tokens (from punctuation) in the target sequence, splitting long segments into smaller chunks for more accurate Viterbi decoding. Set `silence_anchors` to control the sliding window size for silence detection (default: 10). Set to 0 to disable.
- Output JSON key `phoneme_idx` renamed to `phoneme_id` in `phoneme_ts` entries.
- Output JSON key `group_idx` renamed to `group_id` in `group_ts` entries.
- `output_frames_key` parameter options updated: `phoneme_idx` → `phoneme_id`, `group_idx` → `group_id`.

### Added
- `ipa_label` field in `phoneme_ts` and `group_ts` output entries - contains the original espeak-ng IPA phoneme, before mapping to the reduced 66-class set. Useful when you need the full espeak IPA dictionary after alignment.
- `is_estimated` field in `phoneme_ts` and `group_ts` entries - indicates whether a phoneme was directly aligned by Viterbi (`false`) or inserted by the coverage enforcement post-processing (`true`). Downstream tasks can use this to filter out forced insertions.
- `coverage_analysis` per-segment output with `target_count`, `aligned_count`, `missing_count`, `extra_count`, `coverage_ratio`, `missing_phonemes`, and `extra_phonemes`.
- `process_segments()` now supports true batch processing: accepts a list of clips (each with multiple segments) and their corresponding audio waveforms. Embeddings are returned as nested lists `[clip][segment]`.
- Enabled MPS device support for Apple Silicon.

### Fixed
- Batch processing: sequence lengths are now computed before padding, preventing the decoder from aligning padding tokens as real phonemes.
- Batch processing: coverage enforcement (`ensure_target_coverage`) is now padding-aware, ignoring padded positions.

## [0.1.7] - 2025-10-17
- Fixed the rhotics and compound phoneme mappings in [ph66_mapper](bournemouth_aligner/ipamappers/ph66_mapper.py).
- CPU only mapping during checkpoint load in model2i.py
- Batch processing by @JulianaFrancis

## [0.1.6] - 2025-09-30
- `preser` parameter for automatically selecting language suitable model.


## [0.1.5] - 2025-09-10
- `silence_anchors` parameter for spliting search path at long silences.
- `offset_ms=0` parameter in `framewise_assortment` for same audio, multiple segments start offset corrected.
- `ignore_noise=False` parameter to view predicted noise.

## [0.1.4] - 2025-09-02
- `framewise_assortment` updated.
- timestamps_dict won't include frames and compressed frames.
- Use method `framewise_assortment(aligned_ts)` to get the frames assortment as needed.
- Added `extract_mel_spectrum` adapted from https://github.com/NVIDIA/BigVGAN
- Fixed `do_groups=False`.


## [0.1.2] - 2025-08-29
- `enforce_all_targets=False` option in _init_.
- Compressed frames output only option.

## [0.1.1] - 2025-08-24
- Renamed `process_transcription` to `process_sentence`
- Framewise assortment of phoneme_idx with variable output framerate.
- `phoneme_id_to_label`, `phoneme_label_to_id` and `group_id_to_label`, `group_label_to_id` and `phoneme_id_to_group_id`.

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2025-08-19

### Added
- Initial release of Bournemouth Forced Aligner
- Phoneme-level timestamp extraction using CUPE models
- Command-line interface (`balign`)
- Embedding extraction capabilities
- Enhanced forced alignment with confidence scoring
- Word-level alignment from phoneme timestamps
- Automatic model downloading from HuggingFace Hub
- Comprehensive documentation and examples
- (Planned support for multiple languages via phonemizer), currently available pretrained CUPE model is only for English.

### Features
- **Core Alignment**: BFA class for programmatic use
- **CLI Tool**: `balign` command for batch processing
- **Embeddings**: Extract phoneme embeddings for downstream tasks
- **Confidence Scores**: Alignment quality metrics
- **Debug Mode**: Detailed processing information

### Dependencies
- torch>=1.9.0
- torchaudio>=0.9.0
- huggingface_hub>=0.8.0
- numpy>=1.19.0
- click>=8.0.0
- phonemizer>=3.3.0

[2.3.0]: https://github.com/speech-industry/bournemouth-forced-aligner/releases/tag/v2.3.0
[2.2.1]: https://github.com/speech-industry/bournemouth-forced-aligner/releases/tag/v2.2.1
[2.2.0]: https://github.com/speech-industry/bournemouth-forced-aligner/releases/tag/v2.2.0
[2.1.0]: https://github.com/speech-industry/bournemouth-forced-aligner/releases/tag/v2.1.0
[2.0.2]: https://github.com/speech-industry/bournemouth-forced-aligner/releases/tag/v2.0.2
[2.0.1]: https://github.com/speech-industry/bournemouth-forced-aligner/releases/tag/v2.0.1
[2.0.0]: https://github.com/speech-industry/bournemouth-forced-aligner/releases/tag/v2.0.0
[1.1.5]: https://github.com/speech-industry/bournemouth-forced-aligner/releases/tag/v1.1.5
[1.1.3]: https://github.com/speech-industry/bournemouth-forced-aligner/releases/tag/v1.1.3
[1.1.2]: https://github.com/speech-industry/bournemouth-forced-aligner/releases/tag/v1.1.2
[1.1.0]: https://github.com/speech-industry/bournemouth-forced-aligner/releases/tag/v1.1.0
[0.1.7]: https://github.com/speech-industry/bournemouth-forced-aligner/releases/tag/v0.1.7
[0.1.6]: https://github.com/speech-industry/bournemouth-forced-aligner/releases/tag/v0.1.6
[0.1.5]: https://github.com/speech-industry/bournemouth-forced-aligner/releases/tag/v0.1.5
[0.1.4]: https://github.com/speech-industry/bournemouth-forced-aligner/releases/tag/v0.1.3
[0.1.2]: https://github.com/speech-industry/bournemouth-forced-aligner/releases/tag/v0.1.2
[0.1.1]: https://github.com/speech-industry/bournemouth-forced-aligner/releases/tag/v0.1.1
[0.1.0]: https://github.com/speech-industry/bournemouth-forced-aligner/releases/tag/v0.1.0
