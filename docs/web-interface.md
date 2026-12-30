# BFA web interface

A local web app for building speech–text datasets with Bournemouth Forced Aligner. Load a
recording, type or transcribe what is said, align it, then check and correct every phoneme over a
spectrogram or waveform.

It runs on your own computer. Your audio and alignments stay in your browser; the local server
only does the computing and keeps nothing.

> Under construction. The workflow below is complete, but details may still change.
> See [Future development](#future-development).

![The editor: a sentence from LJSpeech aligned, the phoneme /ε/ of "sense" selected, its replacement tokens ranked by the model's probability](assets/screenshots/web-editor-light.webp#only-light)
![The editor: a sentence from LJSpeech aligned, the phoneme /ε/ of "sense" selected, its replacement tokens ranked by the model's probability](assets/screenshots/web-editor-dark.webp#only-dark)

## Start it

```bash
pip install "bournemouth-forced-aligner[web]"
balign --web
```

A browser tab opens at <http://localhost:7860>. Stop the server with Ctrl+C in the terminal.

| Option | What it does |
|---|---|
| `--port 8000` | Use another port (default 7860). |
| `--no-browser` | Do not open a browser tab; open the address yourself. |
| `--device cpu` / `cuda` | Where the models run. Default: the GPU if there is one. |
| `--host 0.0.0.0` | Listen beyond this computer. Anyone who can reach it can run jobs, so only do this on a network you trust. |

The first alignment downloads the aligner model of the language group (~55 MB) and its G2P model
(3-100 MB), once. The first transcription downloads the Whisper model you chose. After that, no
internet is needed.

Chinese, Cantonese, Japanese and Thai are written without spaces, so their text first needs a word
segmenter. Install the matching extra once: `pip install "bournemouth-forced-aligner[yue]"`,
`[ja]` or `[th]`. Mandarin needs nothing extra. Which languages are supported, and in which group:
[language support](language-support.md).

## The screen

![The whole page after aligning a sentence: top bar, input card with the audio and text, and the editor with the phoneme and word tiers under the spectrogram](assets/screenshots/web-overview.webp)

**Top bar.** Every control has a tooltip: hover it.

| Control | What it does |
|---|---|
| **BFA aligner** | Opens this project on GitHub. |
| **Single / Batch** | One recording at a time, or a list of many (see [Batch mode](#batch-mode)). |
| **Language** | Picks the aligner model and the G2P. Set it *before* Align: a clip keeps the language it was aligned with. Click the word "Language" for the list of supported languages. |
| **Whisper** | Model used by Transcribe. Larger is better and slower. |
| **Padding** | Extra audio played before and after a phoneme or word, in ms. 50–100 ms makes short sounds easier to hear. It never changes the alignment. |
| **Uniform seed** | Starts every clip from evenly spread phonemes instead of BFA's boundaries (see [Uniform seed](#uniform-seed-reference-data-that-favours-no-aligner)). |
| **SIL at pauses** | Lets Align put a silence at every pause punctuation mark (see [Pauses](#pauses)). On by default. |
| **VAD: noise / trails / breath** | How Align uses the VAD, a small model that tells speech from silence, breath and other noise (see [The VAD](#the-vad)). Noise and trails on, breath off by default. |
| **Keep audio / days** | Keeps audio in the browser so a reload loses nothing, for this many days. |
| **Guide** | What every phoneme symbol and tone number means. |
| **?** | This page. |

**Input card.** Audio, text, and the Transcribe, Align and Download buttons.

**Editor**, from top to bottom:

1. **Ruler** in seconds. Drag on it, or on the spectrogram, to select a span.
2. **Spectrogram** (or **Waveform**, switch in the toolbar). White lines are phoneme boundaries.
   They are hidden when you are zoomed out too far to tell them apart.
3. **VAD strip** (the **VAD** box in the toolbar shows or hides it): what the VAD hears every
   5 ms. Blue is speech, orange is breath, grey is other noise, and silence is blank. Stronger
   colour means more sure. Hover it for the numbers.
4. **Segment tier**: the text segments.
5. **Phoneme tier**: one box per phoneme.
   - The coloured bar under each box is the model's confidence: red low, green high.
   - An orange dot means you edited it.
   - Entries that are not the text's phonemes are in italics and belong to no word: `SIL` and
     `noise` (grey tint) fill pauses, and `breath` (orange tint) marks a breath the VAD found.
6. **Word tier**.
7. **Overview strip**: the whole recording. The box shows what is on screen; drag it to scroll.

**Inspector**, under the editor: details of what is selected, and the buttons to change it.

## Aligning a recording

1. **Audio…**: choose a WAV, FLAC, OGG or MP3 file (any sample rate). The page starts with a
   demo clip, "butterfly", that you can align right away.
2. Enter what is said:
   - **Single text**: type it all into the box. Best for clips up to about 30 s.
   - **Timed segments**: a table of start, end and text, for long recordings. Segments may leave
     gaps (music, silence) but must not overlap. **+ Add segment** adds a row; ▶ plays one.
   - Or press **Transcribe (Whisper)**, which fills the segment table for you. Always check its
     text: alignment follows the text exactly, so a wrong word becomes wrong phonemes.
3. Text tips:
   - Numbers and acronyms are read out ("1984", "NHS"). Write other abbreviations and symbols as
     words ("doctor", not "Dr.").
   - Punctuation is not spoken, but **pause marks matter**: see [Pauses](#pauses).
   - Type `<SIL>` where the speaker pauses and there is no punctuation.
4. **Align**. The status line says how many phonemes were placed.
5. Correct the result (next section).
6. **Download .vs.json** keeps everything, so you can load it again later. **TextGrid** is for
   Praat.

Aligning again replaces the alignment and discards all edits, so it asks first.

### Pauses

With **SIL at pauses** on, Align writes an optional silence (`SIL`) at every pause mark:
`, . ; : ! ? …`, dashes, and the Chinese marks `，。！？；：、`. Without one, a pause has nowhere to go,
so the phone next to it swallows it. In the 30 s test clip, a 0.6 s pause after "fingertips."
became a 565 ms /p/. The aligner skips a SIL where the speaker did not pause, so leaving this on
costs nothing.

### The VAD

The VAD (huffvad) is a small model next to the aligner. It tells speech from silence, breath
and other noise, such as clicks and bumps. The aligner's own model is reluctant to mark silence,
and a click or a breath can pull a phoneme onto itself. The three switches in the top bar set
what Align does with the VAD. They apply to the next Align and to **Align word**.

| Switch | Default | What it does |
|---|---|---|
| **noise** | on | Penalises phonemes wherever the VAD hears no speech, so a phoneme does not start on a mouse click. Silence is never penalised. |
| **trails** | on | After aligning, a phoneme that ends at a pause grows over speech the VAD still hears just after it, up to 500 ms. This covers trailing edges and soft final consonants. It acts only when that speech stops inside the pause or at the segment's end, so a noisy pause between words is left alone. Starts never move. |
| **breath** | off | Splits each breath the VAD is sure of (at least 70% likely, 200 ms or longer) out of the pause as a `breath` entry. The text's phonemes are never touched. |

A `breath` entry's confidence is the VAD's mean probability of breath over it, recomputed when
you move its edges. To mark a breath by hand, select a `SIL` or `noise` entry and click
**breath**, the first button in the replacement list. To unmark one, relabel it as anything
else.

## Correcting an alignment

### A routine that works

For each clip:

1. Press **▶ All** once to hear it. Set **Padding** to about 80 ms and **Speed** to 50% when
   sounds are short.
2. Go word by word (click a word, then ← → through its phonemes). For each word:
   - If it is far off, run **Align word** (A) first, or drag over where you hear it and use
     **into this span**.
   - Fix its two outer boundaries, then **Spread evenly** (E) if its inside is a mess.
   - Fix the inner boundaries. Play each phoneme (Space) and the word (W) to check.
3. Fix pauses: shorten the phone that swallowed a pause, then insert a `SIL` in the gap.
4. Batch mode: tick **Done**. Download often.

Agree on where boundaries go before several people annotate. Each [phoneme guide](https://github.com/tabahi/zerzabar/blob/main/docs/phoneme-guides/README.md) starts with suggested conventions (stops start at the closure, aspiration belongs
to the stop, and so on).

### Selecting and playing

- Click a phoneme or word in its tier to select it; click a segment in the segment tier.
- ← → move to the previous or next phoneme. Double-click anything to zoom to it.
- Drag on the spectrogram or ruler to select any span. It plays like a phoneme.
- **Space** plays the selection, with the padding. With nothing selected it plays the visible part
  from where you last clicked. **W** plays the selected phoneme's word. **Esc** stops.
- **Loop** repeats until you stop it.
- **Speed** (or `[` slower, `]` faster) plays at 75, 50, 33 or 25%. The audio is stretched in time,
  so the pitch stays natural; a long span takes a moment the first time.

### Moving boundaries

- Drag a boundary in the phoneme or word tier, or on the spectrogram when its line is drawn. The
  cursor turns into ↔ over a boundary. A boundary can never pass its neighbours.
- A boundary two phonemes share moves for both. Between words, it moves both words' edges.
- For exact values, type **Start** and **End** (ms) in the inspector and press Enter.
- Zoom in with Ctrl + wheel, **+**, or a double-click. The wheel scrolls; **Fit** shows everything.

### Changing labels and words

- **Replace with…**: the inspector lists every token of the model.
  - They are sorted by the model's probability for the selected span, and shaded: the darker, the
    more likely.
  - Hover a token to see what it is, with example words. Click it to relabel.
  - Type into the filter to find one by symbol (`t` shows t, tʰ, t͡ʃ …) or by name (`nasal`,
    `rounded`). Enter picks the first match.
  - Only the model's own tokens are offered, because it cannot learn or score anything else.
    On an entry that belongs to no word, **breath** is offered too (see [The VAD](#the-vad)).
- **Word**: moves a phoneme to another word, when it is on the wrong side of a word boundary.
- **Tone** (tonal languages only): named per language, e.g. "214 Tone 3, dipping". It comes
  from the dictionary, and never moves a boundary.
- **Stress** and **Length** are shown only; the model does not predict them.

### Adding, removing, redoing

- **Split** cuts a phoneme in two at its middle. Relabel one half to add a sound the G2P left
  out.
- **Delete** (Del) removes a phoneme and leaves a gap. Click the gap and press **Insert phoneme
  here** to fill it. The new phoneme is the model's best guess for that span: relabel it, for
  example to `SIL`.
- **Spread evenly** (E) shares a word's time out equally between its phonemes.
- **Align word** (A) runs BFA on the selected word alone, in a window of its span ± the padding
  beside the button (150 ms). An isolated word usually aligns much better than inside a long
  sentence.
  - Your labels are kept, fixes included; only the times change.
  - The phonemes just before and after the word are trimmed if they overlap.
  - For a word that is far off, drag over where you hear it, pick the word in the inspector, and
    press **into this span**.
- **Undo / Redo**: Ctrl+Z / Ctrl+Shift+Z (or Ctrl+Y), up to 200 steps per clip. They are lost on
  reload.

After every edit, confidence is recomputed from the model's own probabilities, and words and the
per-phoneme lists are rebuilt the way BFA builds them.

## Batch mode

1. Switch to **Batch**. Drop audio files into the panel on the left, or **Choose files**. Add the
   `.vs.json` files you downloaded earlier to carry on where you stopped.
2. Each `.vs.json` is paired with its audio by the `audio_file` name stored inside it. Older files
   without one pair by name: `x.vs.json` goes with `x.wav`.
3. Click a file to open it. Its badges show its state: `no audio`, `not aligned`, `uniform`,
   `edited`, `done`.
4. Align, correct and tick **Done** on each, as in single mode.
5. **Download all (.zip)** saves every aligned clip's `.vs.json` at once.
6. **Clear list** removes everything from this browser. Download first.

## Uniform seed: reference data that favours no aligner

Annotators who correct an aligner's output tend to keep its boundaries. On L2-ARCTIC, 89% of the
hand-checked phone onsets sit exactly on the MFA alignment the annotators started from, so that
corpus scores any MFA-like aligner too well. To build data that is fair to every aligner, present
or future, turn on **Uniform seed** before you start:

- After **Align**, each word boundary is moved a random 20–40 ms earlier or later. A boundary two
  words share moves once, so they stay adjacent. Then each word's phonemes are spread evenly
  across it. Words, labels and tone are kept; no aligner's phoneme boundary is left, so every
  boundary in the result is the annotator's own call.
- Turning it on resets every alignment in the browser that is not seeded yet; it asks first.
  Batch `.vs.json` files imported while it is on are reset the same way.
- A file that already carries a uniform seed is never reset again, so corrections are safe.
- **Align word** puts BFA's boundaries back for that word. Its phonemes are marked
  `"realigned": true` so they can be told apart later. Use it sparingly in this mode.
- The badge next to the file name shows the clip's seed; hover it for details.

## Phoneme and tone guide

**Guide** in the top bar opens a searchable list of every phoneme of the current language's
model. Each entry has its name, what it sounds like, real example words (written the way the G2P
writes them, which is exactly what the aligner sees), and the languages that use it most.
**Group** switches to another language group. The **Tones** tab explains the tone numbers of
Mandarin, Cantonese, Vietnamese and Thai.

The same text appears when you hover a phoneme in the editor or a token in the replacement list.
The full guides, with suggested boundary conventions per group, are the
[phoneme guides](https://github.com/tabahi/zerzabar/blob/main/docs/phoneme-guides/README.md): one per language group, and one for the tones.

![The guide for mbfa-latin: each phoneme with its name, what it sounds like, example words and the languages that use it most](assets/screenshots/web-guide.webp)

## Keyboard shortcuts

Shortcuts work when no text field has the focus.

| Key | Action |
|---|---|
| Space | Play the selection (or the visible part); again to stop |
| Esc | Stop |
| ← → | Previous / next phoneme |
| W | Play the selected phoneme's word |
| E | Spread the selected word evenly |
| A | Align the selected word alone (or into the dragged span) |
| [ ] | Slower / faster playback |
| Del, Backspace | Delete the selected phoneme |
| Ctrl+Z, Ctrl+Shift+Z / Ctrl+Y | Undo, redo |
| Ctrl + wheel, wheel | Zoom, scroll |
| Double-click | Zoom to a phoneme, word or segment |
| Enter (in the token filter) | Relabel with the first match |

## What is in the downloaded files

A `.vs.json` from here is BFA's ordinary output format (see the
[developer guide](developer-guide.md#output-format)), with a few additions:

| Field | Where | Meaning |
|---|---|---|
| `audio_file` | header | Name of the audio file; used to pair files in batch mode |
| `duration` | header | Length of the audio, in seconds |
| `edited` | segment, phoneme | Changed by hand |
| `realigned` | phoneme | Placed by **Align word** |
| `auto: "breath"` | phoneme | A `breath` entry (`phoneme_label` and `ipa_label` are `breath`, `inserted` is true). `phoneme_id` is the model's `noise` id, a placeholder. |
| `seed` | header | Uniform seed: method, the 20–40 ms range, the random number generator and its seed, date |
| `seed_words_ts`, `seed_phoneme_ts` | segment | The seeded times the annotator started from. Compare them with the final times to measure how far each boundary was moved |

The seed's offsets themselves are not stored, so a seeded file does not reveal the alignment it
came from.

The **TextGrid** has a words tier and a phonemes tier (IPA labels) covering every segment. Tone,
confidence and edit marks are not included.

## Where your work is kept

- Everything is saved in the browser (IndexedDB) as you work. It reaches your disk only when you
  download it, so download regularly.
- Each save is read back to check it was kept. If the browser runs out of space, a red banner
  says so. Download your work, then turn off **Keep audio** or clear the batch list.
- With **Keep audio** on, audio and its spectrogram are stored too, for the number of days set
  beside it. With it off, only alignments are kept, and after a reload you choose the audio again.
- Settings (language, speed, padding …) are remembered per browser.
- Another browser, a private window or another computer starts empty: move work between them
  with the `.vs.json` files.

## Troubleshooting

| Problem | What to do |
|---|---|
| Red banner "Cannot reach the BFA server" | The terminal running `balign --web` was closed. Start it again and reload the page. |
| Align is slow the first time | It is downloading the models for the language (about 165 MB for English). Later runs start in seconds. |
| "audio not loaded — choose the file again" | The audio was not kept (Keep audio off, or it expired). Choose the same file; the alignment is still there. |
| Alignment failed for Chinese, Japanese or Thai | Install the segmenter extra (see [Start it](#start-it)) and restart the server. |
| A pause is swallowed by a phoneme | Check that **SIL at pauses** is on and the text has punctuation there, or type `<SIL>`. Or shorten the phoneme and insert a `SIL`. |
| A word is badly off | Select it and press A, or drag over it and use **into this span**. |
| Boundaries cannot be dragged on the spectrogram | You are zoomed out too far; zoom in, or drag them in the phoneme tier. |
| Browser storage full | Download everything, then turn off Keep audio or clear the batch list. |

## How it works

### Files

```
web_interface/
  server.py        Flask app and routes; `balign --web` starts it
  engine.py        model cache, job queue, the align / align_word / analyze / transcribe jobs
  static/
    index.html     the page
    app.css        styles (light and dark)
    js/app.js      wiring: top bar, input card, inspector, batch list, guide, keyboard
    js/view.js     the editor canvas: drawing, hit testing, dragging, zoom
    js/model.js    the alignment and every edit on it; uniform seed; Align word merge; export
    js/audio.js    decoding, playback, time-stretch (WSOLA) for slow playback
    js/api.js      jobs and the packed arrays the server sends
    js/store.js    IndexedDB storage with verified saves
    js/tooltip.js  the tooltips
    js/zip.js      the batch zip
    guides/        phoneme and tone guides as JSON (generated)
    demo/          the "butterfly" demo clip
```

There is no build step and no CDN: the page works offline. In the repository this directory sits
at the top level; pip installs it as `bournemouth_aligner.web_interface` (see `setup.py`). The
guides are a copy that ZerZabar's [`scripts/build_phoneme_guides.py`](https://github.com/tabahi/zerzabar/blob/main/scripts/build_phoneme_guides.py) writes with
`--json web_interface/static/guides`. The descriptions are written in that script.

### Server

The browser sends the audio with every job, so the server never stores, lists or reads user
files.

| Route | Does |
|---|---|
| `GET /api/info` | Version, device, languages by group, Whisper models, tone vocabulary, demo clip |
| `GET /api/inventory?lang=` | The language group's token list and phoneme groups, without loading a model |
| `POST /api/jobs` | Starts a job (`kind`, `params` JSON, `audio`); returns its id |
| `GET /api/jobs/<id>` | The job's state, stage and result; the page polls this |

| Job | Does |
|---|---|
| `align` | BFA on the given segments (`punctuation_sil`, `vad_noise`, `vad_trails` and `vad_breath` from the switches). Returns the `.vs.json` plus the analysis |
| `align_word` | BFA on one word in a window (`vad_noise` and `vad_trails`; breath is never labelled here). The word's current labels go in as `gold_ph`, so the G2P is not used. Returns the phonemes' times |
| `analyze` | Only the analysis, for a `.vs.json` loaded from disk |
| `transcribe` | Whisper (through `transformers`, long-form) into timed segments |

- One worker thread runs jobs in order.
- At most two aligners (one per language group) and one Whisper model stay loaded.
- The analysis is what the editor draws and scores with:
  - an 80-band mel spectrogram with 5 ms steps, as uint8
  - per segment, the model's per-frame phoneme (and tone) probabilities, square-root-scaled to
    uint8
  - per segment, the VAD's speech / silence / breath / other-noise probabilities on the same
    frames, scaled the same way (`vad`). A clip saved before the VAD existed has none. The strip
    is then hidden, and `breath` confidences are left as they were.
- Confidence is the peak probability over a phoneme's own frames, as BFA computes it, so the
  browser can recompute it after every edit without asking the server.
- The VAD switches are written onto the shared aligner at the start of every job, so one job's
  choice does not carry over to the next.

## Future development


- **ONNX models on the server.** People will mostly run this on laptops, so speed matters. The
  aligner network moves to ONNX Runtime, hoped to be about twice as fast. The models stay on the
  backend; nothing moves into the browser. The web side needs no change as long as `BFA` keeps
  `process_segments` and `frame_posteriors`; the work is in the core. The current ONNX export in
  `bournemouth_aligner/cpp_onnx/` covers only the old CUPE/ph66 models. Measure laptop times
  before and after: torch CPU against ONNX, with the G2P left as it is.
- **An all-in-one installer** for people with no programming experience, especially linguists:
  one download for Windows, macOS and Linux that bundles Python, a CPU build of PyTorch, the
  models, and a start menu entry or desktop icon that opens the page. The segmenter extras for
  Japanese, Cantonese and Thai should be included.
- **std models only.** The ph66 set is good for benchmarks, but it needs espeak-ng, which is
  fickle to install on Windows and macOS. The std models need only a PyTorch (later ONNX) model,
  which packs easily. ph66 will not be offered in the interface.
- **Annotation work:**
  - Record the annotator's name and the time spent per clip in the `.vs.json`, to plan work
    (for example a one-person-week budget) and report it.
  - A script that compares two annotators' files (inter-annotator agreement), and seeded against
    final times (how far boundaries were moved).
  - Faster pause fixing: one key to turn the selection into a `SIL`, or to cut a pause out of the
    phoneme that swallowed it.
  - Detach a shared boundary (for example Alt-drag) to open a gap without deleting a phoneme.
  - Keep undo history across reloads.
- **Long recordings.** The 5 ms spectrogram is about 10 MB per 10 minutes of audio. Use a coarser
  step when zoomed out, or send it in tiles.
- **Tests.** pytest for `engine.py`, and a browser smoke test under `tests/`. The checks so far
  were Playwright scripts run by hand.
