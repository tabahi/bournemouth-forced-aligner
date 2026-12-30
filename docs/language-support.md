# Language support

BFA turns the text into phonemes, then finds each phoneme in the audio. It has two phoneme sets for this, each with its own
text-to-phoneme tool (G2P) and its own models:

| | `std` (default) | `ph66` |
|---|---|---|
| Text to phonemes | [ZerZabar](https://github.com/tabahi/zerzabar) | [espeak-ng](https://github.com/espeak-ng/espeak-ng) |
| Phonemes | 266 in all; each model has the ones its languages need | the same 66 labels for every language |
| Models | `mbfa-*`, one per writing system, and one for English | `CUPE-3-en` for English, `CUPE-3-mls7` for the rest |
| Languages | 83, tonal ones included | those espeak-ng reads, without the tonal ones, Japanese and Korean |
| Tone, stress, length | yes | no |
| Choose it when | you want any language but English, or tone and stress | you want the most accurate English boundaries |

Already have the phonemes? Both sets also take [IPA](#already-phonemized-input) instead of text.

## The std set

### Languages and models

Pass a language code and BFA picks the model: `BFA(preset="fr")`, or `--preset=fr`. `balign --list-presets` prints the list.

| model | trained on | also aligns |
|---|---|---|
| `mbfa-english` | English `en` `en-US` `en-GB` | |
| `mbfa-latin` | Afrikaans `af`, Azerbaijani `az`, Bosnian `bs`, Catalan `ca`, Czech `cs`, Danish `da`, Dutch `nl`, Estonian `et`, Filipino `tl`, Finnish `fi`, French `fr` `fr-CA`, Galician `gl`, German `de`, Hungarian `hu`, Icelandic `is`, Indonesian `id`, Irish `ga`, Italian `it`, Lithuanian `lt`, Luxembourgish `lb`, Malay `ms`, Maltese `mt`, Māori `mi`, Norwegian `nb`, Polish `pl`, Portuguese `pt` `pt-BR`, Romanian `ro`, Slovak `sk`, Slovenian `sl`, Spanish `es` `es-419` `es-MX`, Swahili `sw`, Swedish `sv`, Turkish `tr`, Uzbek `uz`, Welsh `cy` `cy-sw` | Albanian `sq`, Aragonese `arg`, Basque `eu`, Egyptian (transliterated) `egy`, Esperanto `eo`, Ido `io`, Interlingua `ia`, Latin `la` `la-eccl`, Middle English `enm`, Northern Sami `se`, Old English `ang`, Papiamento `pap`, Turkmen `tk` |
| `mbfa-cyrillic` | Belarusian `be`, Bulgarian `bg`, Croatian `hr` (Serbo-Croatian `hbs` `hbs-Cyrl`), Kazakh `kk`, Macedonian `mk`, Russian `ru`, Serbian `sr`, Ukrainian `uk` | Adyghe `ady`, Bashkir `ba`, Tatar `tt` |
| `mbfa-cjk` | Mandarin `zh` `zh-Hant`, Cantonese `yue` | |
| `mbfa-japanese` | Japanese `ja` | |
| `mbfa-vietnamese` | Vietnamese `vi` `vi-c` `vi-s` | |
| `mbfa-thai` | Thai `th` | |
| `mbfa-abjad` | Arabic `ar`, Pashto `ps`, Persian `fa`, Sindhi `sd`, Urdu `ur` | Kurdish `ku`, Syriac `syc`, Uyghur `ug` |
| `mbfa-brahmic` | Hindi `hi`, Odia `or`, Tamil `ta` | Sanskrit `sa` |
| `mbfa-other-alphabetic` | Amharic `am`, Armenian `hy` `hy-west`, Georgian `ka`, Greek `el`, Korean `ko` | Ancient Greek `grc` |
| `mbfa-fallback` | 63 languages from every group | any [other language](#rare-languages) |

- **"Also aligns"** languages were not in the model's training data. They are aligned through the phonemes they share with
  the trained ones, so expect less accuracy.
- **To change language**, use `aligner.load_model(preset="ru")`.
- **For one model over English and other latin-script languages**, name it: `BFA(preset="en-us", model_name="mbfa-latin")`.
- **Codes** are accepted in several spellings (`pt-br`, `deu`, `en-us`). An unknown language raises
  `UnsupportedLanguageError`.
- **Not supported**: Khmer, Burmese, Min Nan and Isan. Align them [from IPA](#already-phonemized-input).

Training data and the other models that can be chosen by name are in [About the models](about-models.md).

### From text to phonemes

ZerZabar reads the text in these steps:

1. **Split** the text into words.
2. **Read** each word: from a pronunciation dictionary, or with a neural model if the dictionary does not have it.
3. **Separate** stress, length and tone from the phonemes.
4. **Match** each phoneme to a token of the aligner's model.

BFA adds a place for a pause at the punctuation. *"I live here, near 3 churches."* becomes:

| word | phonemes | read by |
|---|---|---|
| I | `a ɪ` | dictionary |
| live | `ɫ ɪ v` or `ɫ a ɪ v` | dictionary; [the audio decides](#heteronyms) |
| here | `h i ɹ` | dictionary |
| , | `SIL` | |
| near | `n ɪ ɹ` | dictionary |
| 3 | `θ ɹ i` | number |
| churches | `t ʃ ɝ t ʃ ɪ z` | dictionary |

To see this for your own text, call `aligner.phonemize_sentence(text)`.

### Word segmentation

Most languages put spaces between words. Mandarin, Cantonese, Japanese and Thai do not, so the text is split first:
`我知道` → `我` `知道`. Japanese words come back in katakana: `東京` → `トーキョー`. Mandarin needs nothing extra; the others need
a package, and BFA says so if it is missing:

| language | install |
|---|---|
| Japanese | `pip install "bournemouth-forced-aligner[ja]"` |
| Cantonese | `pip install "bournemouth-forced-aligner[yue]"` |
| Thai | `pip install "bournemouth-forced-aligner[th]"` |

### How a word is read

- **Numbers** are read out and stay one word: `50%`, `1984`, `21st`.
- **Acronyms** in capitals are spelled in English: *NHS*. So case matters: *US* is spelled, *us* is a word.
- **Symbols and abbreviations** such as `£` and "Dr." are not read: write them out.
- **New and rare words** are guessed by the neural model. In Pashto that is almost every word, because its dictionary is
  nearly empty.

The output's `ipa_source` says how each word was read (`lexicon`, `number`, `model` and
[others](https://github.com/tabahi/zerzabar/blob/main/introduction.md#how-a-word-is-read)). If a word is read wrong, fix it with a [pin](#pins).

### Heteronyms

Some words are written the same and said differently: *I live here* and *live music*, *to record* and *the record*. The spelling does
not say which one is meant, and the wrong reading puts wrong phonemes on the audio.

BFA has the recording, so it can check. It takes the first of these that applies:

1. **You marked the reading** in the text: `live^2` is the second reading.
2. **The words around it settle it**, for some words: ZerZabar reads *we use* with a z and *the use* with an s.
3. **The audio decides.** BFA aligns the segment with each reading and keeps the one that fits best.

ZerZabar lists the readings for English, French, Russian, Mandarin and Urdu. On TIMIT the final reading was right 85% of the time with
`mbfa-latin`. The audio is a good judge when a full vowel differs (*live*), and close to a guess when only an unstressed
vowel does. The segment's `heteronyms` lists what was chosen:

```python
{"word_num": 1, "word": "live", "readings": ["ɫˈɪv", "ɫˈaɪv"], "reading": 1, "by": "audio"}
```

`choose_readings=False` (`--first-reading`) skips step 3 and takes the first reading. So does a segment longer than
`duration_max`. ZerZabar's own [heteronym modes](https://github.com/tabahi/zerzabar/blob/main/docs/heteronyms.md) work from the text alone.

### Pins

A pin fixes the pronunciation of a word everywhere:

```python
aligner = BFA(preset="en-us", pins={"Islington": "ˈɪzlɪŋtən"})
aligner = BFA(preset="en-us", pins="my_pins.tsv")      # or --pins my_pins.tsv
aligner.pin("Nvidia", "ɛnˈvɪdiə")                      # later on; aligner.unpin("Nvidia") undoes it
```

The file has one `lang  word  ipa` per line, separated by tabs ([format](https://github.com/tabahi/zerzabar/blob/main/introduction.md#pins)). To fix a word in one place
only, write the IPA in the text: `say [[ˈɡɪf]] now`.

### Stress and length

IPA writes stress and length as marks: `ˈ` `ˌ` before a syllable, `ː` `ˑ` after a sound. They are taken off, so `ˈaː` and `a` are the
same phoneme for the aligner, and are given in the output as numbers, one per phoneme:

| | values |
|---|---|
| `stress` | 0 none, 1 primary `ˈ`, 2 secondary `ˌ`; on the vowel of the syllable |
| `length` | 0 short, 1 half-long `ˑ`, 2 long `ː` |

They come from the dictionary or the neural model, not from the audio. You can set them in the text: `re!cord` puts the stress on
that letter, `sea~` makes it long. See [marks in the text](https://github.com/tabahi/zerzabar/blob/main/introduction.md#marks-for-stress-length-and-tone).

### Tone

Mandarin, Cantonese, Vietnamese and Thai have a `tone` for each phoneme, 0 for none. It sits on the vowel of the syllable. Like stress, it is
the dictionary's tone and not what the speaker did. The [phoneme guides](https://github.com/tabahi/zerzabar/blob/main/docs/phoneme-guides/README.md) explain the tone
numbers.

### Silence and breath

Pauses are marked in two steps, one from the text and one from the audio.

- **From the text**: every pause mark (`, . ; : ! ? …`, dashes, and those of other scripts) becomes a `SIL`. It is only an offer: if the
  speaker does not pause there, it is skipped. A pause may also fall between any two words. `<SIL>` in the text adds one
  by hand, and `punctuation_sil=False` (`--no-punctuation-sil`) ignores the punctuation.
- **From the audio**: what no phoneme covers is labelled `SIL` if it is quiet, or `noise` if it is not. A small built-in model, the
  [VAD](developer-guide.md#the-vad-22), keeps phonemes off breaths and clicks. With `vad_breath=True` (`--vad-breath`) breaths get
  their own label, `breath`.

Entries that come from the audio have `"inserted": true` and belong to no word. This second step works the same in the ph66 set.

### Phonemes and tokens

Each model knows a fixed list of phonemes. One that is not in the list becomes its nearest token, two tokens, or as a last
resort `<unk>`. Many affricates and diphthongs become two: English /aɪ/ → `a` `ɪ`, each with its own time. The
[phoneme guides](https://github.com/tabahi/zerzabar/blob/main/docs/phoneme-guides/README.md) say what each token sounds like, where its boundaries go, and which
models have it.

### Rare languages

`lang="rare"` stands for every language BFA has no code for. It uses `mbfa-fallback`, which knows all 266 phonemes. Give the
phonemes [in IPA](#already-phonemized-input) if you can: with ordinary text, ZerZabar has to guess the pronunciation from the
spelling.

```bash
balign recording.wav "ˈmamə | ˈmɨla ˈramu" --lang=rare --ipa
```

## The ph66 set

```bash
pip install "bournemouth-forced-aligner[ph66]"      # and the system package: apt-get install espeak-ng
```

```python
aligner = BFA(preset="en-us", phoneme_set="ph66")   # or --preset=en-us --phoneme-set=ph66
```

### Languages and models

- **English** is aligned with `CUPE-3-en`, the most accurate English model BFA has.
- **Every other language** is aligned with `CUPE-3-mls7`, trained on German, Spanish, French, Italian, Dutch, Polish and
  Portuguese. Other languages use the nearest sounds of those, with a warning.
- **Not covered**: Chinese, Vietnamese, Thai, Burmese, Japanese and Korean. The 66 labels have no tone.
- **Codes** are [espeak-ng's](https://github.com/espeak-ng/espeak-ng/blob/master/docs/languages.md).

### From text to phonemes

BFA splits the text at spaces and punctuation, and a pause mark becomes a `SIL`. espeak-ng then reads each word by itself, without
stress marks. It writes several hundred different symbols over all its languages, so BFA reduces them to the 66 labels:

| step | example |
|---|---|
| A symbol with a label keeps it | `tʃ` → `tʃ`, `aɪ` → `aɪ` |
| A symbol without one gets the nearest | `œ` → `ø`, `ᵻ` → `ɪ`, `ɜː` → `ʌ`, `ɬ` → `l` |
| Nasal vowels lose the nasality, most long consonants the length | `ɑ̃` → `a`, `tː` → `t` |
| Vowel + r is split in two | *car* `ɑːɹ` → `a:` `ɹ`, *fire* `aɪɚ` → `aɪ` `ɹ` |
| A syllabic consonant gets a vowel | `n̩` → `ə` `n` |
| Any other combination is split into parts that have a label | `ɔø` → `ɔ` `ø` |
| What has no match is left out | `ʔ` |

`ipa_label` in the output keeps espeak-ng's symbol. When one symbol became two labels, the second has `ipa_label: "-"`.

What to keep in mind:

- **Write numbers out.** espeak-ng reads digits, but runs the words together, and a sound can be lost: "1984" loses a d.
- **Heteronyms** always get the same reading, because each word is read by itself: *read* is always `ɹ i: d`.
- **Pins and marks in the text** work in the std set only.
- **The output** has no `tone`, `stress` or `length`, and uses the keys `ph66` and `pg16` instead of `local_ph` and `gold_phg`.

## Already-phonemized input

You can give BFA phonemes instead of text. Write them in IPA and add `--ipa`, or `ipa=True` in Python. BFA then aligns what you wrote and
uses no G2P. This is useful when you have transcribed what the speaker really said, or when BFA does not know the language.

**On the command line**

```bash
balign butterfly.wav "ˈbʌɾɚflaɪ" --ipa --preset=en-us
```

**In Python**

```python
aligner = BFA(preset="en-us")
audio = aligner.load_audio("butterfly.wav")
result = aligner.process_sentence("ˈbʌɾɚflaɪ", audio, ipa=True)
```

**For several segments**, use `ipa` in place of `text`. You can mix the two:

```python
segments = [{"start": 0.0, "end": 2.1, "text": "She said"},
            {"start": 2.1, "end": 3.0, "ipa": "ˈbʌɾɚflaɪ"}]
result = aligner.process_segments([{"segments": segments}], [audio])
```

**From a Praat TextGrid**, name the tier that has the IPA. Each interval is aligned by itself:

```bash
balign recording.wav recording.TextGrid --tier=ipa --ipa --preset=en-us --textgrid=aligned.TextGrid
```

### How to write it

- **A space** ends a word: `ˈmamə ˈmɨla`. The phonemes inside a word need no spaces between them.
- **`|` or a comma** is a pause: `ˈmamə | ˈmɨla`.
- **A tie bar** makes two letters one phoneme: `t͡ʃ`. Without it, `tʃ` is two.
- **Stress, length and tone** (`ˈ` `ˌ` `ː` `˥˩`) can be written or left out.

### Which language to choose

The language only picks the model, so take one that has your phonemes. For a language BFA does not know, use `lang="rare"`.

A phoneme the model does not have is replaced by its nearest (`xʷ` → `x`), or becomes `<unk>` with a warning. To see what BFA will align,
call `aligner.phonemize_ipa("ˈbʌɾɚflaɪ")`. If a phoneme becomes `<unk>`, see how BFA writes a similar word:
`aligner.phonemize_sentence("butterfly")`.

IPA works in the ph66 set too, without espeak-ng reading anything. There, stress and tone are dropped, and a phoneme that
cannot be matched is left out with a warning.
