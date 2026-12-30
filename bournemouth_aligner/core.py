'''
Bournemouth Forced Aligner - phoneme-level timestamps from audio and text.

Text is phonemized, audio goes through a CNN phoneme model (120 ms context-free windows, one
posterior per 5 ms frame), and the two are matched by the segmental Viterbi the model was
trained against. Inputs are a sentence or an SRT-style segment list; outputs are per-phoneme,
per-group and per-word timestamps with confidences, optionally as a Praat TextGrid or with
pooled embeddings.

## Two phoneme sets, one aligner

    phoneme_set="std"   (default)  ZerZabar phonemes, decoded by a p4mbfa checkpoint
    phoneme_set="ph66"             espeak-ng + ph66,      decoded by a p3cupe checkpoint

A phoneme set is a phonemizer and the label space its ids live in (`phonemizers/`); a model
family is a checkpoint format whose head emits exactly that label space (`p3cupe/`,
`p4mbfa/`). The pairing is fixed, so naming either one settles the other, and a checkpoint
path settles both. Everything below this line - windowing, decoding, the output
format - is the same code for the two.

The one structural difference: p3cupe has a single label space for every language, while a
p4mbfa checkpoint belongs to one LANGUAGE GROUP (latin, cyrillic, cjk, ...). The language picks
the group and the group picks the checkpoint (`presets.py`).

The models are the published ones and nothing else: `mbfa-latin`, `mbfa-latin-benchmark`,
`mbfa-latin-noEnglish`, `mbfa-cyrillic`, `mbfa-cjk`, `mbfa-japanese`, `mbfa-vietnamese`,
`mbfa-thai`, `mbfa-abjad`, `mbfa-brahmic`, `mbfa-other-alphabetic` (std) and `CUPE-3-en`,
`CUPE-3-en-base`, `CUPE-3-mls7` (ph66), each a Hugging Face repository fetched on first use
(`hub.py`), or the same thing on disk through `ckpt_path`.

## What places a boundary

The model's posteriors ARE the boundary detector. Each phone is trained to peak at 1.0 across its
own segment and fall to exactly 0.5 at each of its two boundaries, where the neighbour rises
through 0.5, so a boundary is the CROSSING of two posteriors - a continuous quantity, read off
by interpolation rather than snapped to a frame. There is no blank class, no CTC lattice and no
post-hoc onset snapping; `segmental/aligner.py` places every onset inside one global search.

Every timestamp comes from `time_ms(frame f) = f * 5.0`, exactly: the window stride advances a
whole number of output frames, so the stitched grid is the model's own conv grid with no
correction term. See `segmental/windowing.py`.
'''

import collections
import json
import os
import traceback
from concurrent.futures.process import BrokenProcessPool

import torch
import torchaudio
import torch.nn.functional as F

from . import hub
from . import nonspeech as _nonspeech
from . import presets as _presets
from . import vad as _vad
from . import huffvad as _huffvad
from .huffvad import post as _huffvad_post
from .extractors import load_extractor
from .phonemizers import make_phonemizer
from .segmental import align_batch
from .utils import (dict_to_textgrid, read_audio, read_textgrid, weighted_pool_embeddings, _calculate_confidences,
                    convert_to_ms, detect_device_automatically,
                    plot_mel_alignment as _plot_mel_alignment)

# Phonemes per second above which a segment that lost its alignment is also reported as having
# suspiciously much text for its audio. English runs ~10-13 /s in normal delivery.
DENSE_PHONEMES_PER_SECOND = 15.0

# Which language group's model has which phoneme, for the warning about IPA a model cannot align.
_TOKENS_BY_GROUP_URL = ("https://github.com/tabahi/zerzabar/blob/main/docs/phoneme-guides/"
                        "tokens-by-group.md")


_SONORANT_GROUPS = ('vowel_close', 'vowel_mid', 'vowel_open', 'nasal', 'lateral', 'rhotic',
                    'glide')
_FRICATIVE_GROUPS = ('fricative_vl', 'fricative_vd', 'affricate', 'glottal')


def _class_kinds(id_to_label, n_classes):
    """'son' / 'fric' / None per class id, by phoneme feature group."""
    from .g2p import phoneme_features
    phoneme_group, GROUP_NAMES = phoneme_features.phoneme_group, phoneme_features.GROUP_NAMES
    kinds = [None] * n_classes
    for i in range(n_classes):
        label = id_to_label.get(i, '')
        if label in ('SIL', 'noise', '<unk>', '<blank>', ''):
            continue
        try:
            g = GROUP_NAMES[phoneme_group(label)]
        except Exception:
            continue
        kinds[i] = 'son' if g in _SONORANT_GROUPS else 'fric' if g in _FRICATIVE_GROUPS else None
    return kinds


def _energy_depths(kinds, son_db, fric_db):
    """Per class, how far (dB) under the speech level a frame may lie before it is penalised."""
    inf = float('inf')
    return [son_db if k == 'son' else (fric_db if k == 'fric' and fric_db is not None
                                       else inf) for k in kinds]


def frame_energy_db(wavs, wav_lens, n_frames, frame_stride, window=160, ref_pct=95.0):
    """
    Level of each model frame, in dB relative to its clip's speech level.

    Frame t is the `window`-sample (10 ms) stretch centred on the middle of output frame t
    (`t * frame_stride + frame_stride / 2`). The reference is the clip's `ref_pct` percentile
    frame level - roughly its loud vowels - so the values are comparable across microphones
    and gains. [B, n_frames] float; frames past a clip's end are -100.
    """
    b = wavs.shape[0]
    out = torch.full((b, n_frames), -100.0)
    x = wavs.detach().float().cpu()
    for i in range(b):
        n = int(wav_lens[i])
        sig = x[i, :n].double()
        c = torch.cat([torch.zeros(1, dtype=torch.float64), torch.cumsum(sig * sig, 0)])
        centre = torch.arange(n_frames, dtype=torch.long) * int(frame_stride) \
            + int(frame_stride) // 2
        a = (centre - window // 2).clamp(0, n)
        e = (centre + window // 2).clamp(0, n)
        width = (e - a).clamp(min=1).double()
        db = 10.0 * torch.log10((c[e] - c[a]) / width + 1e-10)
        ok = centre < n
        if ok.any():
            ref = torch.quantile(db[ok], ref_pct / 100.0)
            out[i] = torch.where(ok, db - ref, torch.full_like(db, -100.0)).float()
    return out


def frame_voicing(wavs, wav_lens, n_frames, frame_stride, window=400, min_lag=40,
                  max_lag=320, chunk_frames=6000):
    """
    Periodicity of each model frame: the peak of the normalised autocorrelation of a
    `window`-sample (25 ms) Hann-windowed stretch centred on the frame, over lags `min_lag` ..
    `max_lag` samples (50-400 Hz at 16 kHz). ~0.6 in vowels, ~0.25 in silence, breath and
    clicks. [B, n_frames] float, 0 past a clip's end.

    Frames are taken `chunk_frames` (30 s) at a time: all at once took about 3.5 MB of RAM
    per second of audio (4.2 GB at 20 min). Each frame is computed on its own, so the output
    does not depend on the chunking.
    """
    b = wavs.shape[0]
    out = torch.zeros(b, n_frames)
    x = wavs.detach().float().cpu()
    win = torch.hann_window(window)
    nfft = 1 << (2 * window - 1).bit_length()
    for i in range(b):
        n = int(wav_lens[i])
        sig = F.pad(x[i, :n], (window // 2, window))
        centre = torch.arange(n_frames) * int(frame_stride) + int(frame_stride) // 2
        ok = centre < n
        m = int(ok.sum())
        if m == 0:
            continue
        offs = torch.arange(window)[None, :]
        for c0 in range(0, m, chunk_frames):
            c1 = min(m, c0 + chunk_frames)
            fr = sig[centre[c0:c1, None] + offs]
            fr = (fr - fr.mean(1, keepdim=True)) * win
            spec = torch.fft.rfft(fr, nfft)
            ac = torch.fft.irfft(spec.real ** 2 + spec.imag ** 2, nfft)[:, :max_lag + 1]
            peak = ac[:, min_lag:max_lag + 1].max(1).values / ac[:, 0].clamp(min=1e-8)
            out[i, c0:c1] = peak.clamp(0.0, 1.0)
    return out


def word_boundaries(word_num):
    """[S] bool: True after the last phone of each word (but the sentence's last)."""
    w = list(word_num or [])
    return [i + 1 < len(w) and w[i] != w[i + 1] for i in range(len(w))]


class BFA:
    """
    Align phoneme-level timestamps from audio and text.
    URL: https://github.com/speech-industry/bournemouth-forced-aligner
    """

    def __init__(self, preset="en-us", model_name=None, lang='en-us',
                 duration_max=30, device="auto", boundary_bonus_weight=None,
                 sub_frame_onsets=True, min_phone_frames=None, soft_phone_frames=None,
                 boundary_contrast_frames=None, bad_confidence_threshold=0.6, low_confidence_level=None,
                 warn_level=1,
                 phoneme_set=None, ckpt_path=None, g2p_model_dir=None, g2p_device=None,
                 g2p_cache_size=None, g2p_revision=None, pins=None, use_dictionary=True,
                 g2p_rules=True, punctuation_sil=True, choose_readings=True, n_jobs=1,
                 decoder=None,
                 fill_nonspeech=True, vad=True, vad_noise=True, vad_trails=True,
                 vad_breath=False):
        """
        Initialize the BFA phoneme timestamp extractor.

        Args:
            preset (str or None): Language preset, e.g. "en-us", "de", "ru", "zh". Selects the
                language and, through it, the checkpoint. `None` loads no model, and
                `load_model()` must be called before aligning anything.
            model_name (str, optional): A published model, overriding the preset's choice:
                "mbfa-latin", "mbfa-latin-benchmark", "mbfa-latin-noEnglish", "mbfa-cyrillic",
                "mbfa-cjk", "mbfa-japanese", "mbfa-vietnamese", "mbfa-thai", "mbfa-abjad",
                "mbfa-brahmic", "mbfa-other-alphabetic", "mbfa-english", "mbfa-urdu",
                "mbfa-fallback" (std) or "CUPE-3-en", "CUPE-3-en-base",
                "CUPE-3-mls7" (ph66),
                or any Hugging Face repository id in the same layout. Downloaded on first use
                (`hub.resolve_model`).
            lang (str): Language code for phonemization. Only overridden by `preset` while it
                is still the default. For the std phoneme set any BCP 47 code ZerZabar
                covers, in any case ("en", "en-GB", "pt-br", "zh-Hant", "ja"), or "rare" for a
                language without a code here: it is aligned with mbfa-fallback, or with the model
                `model_name` gives, from IPA or from the G2P's guess; for ph66 an
                espeak-ng code, see
                https://github.com/espeak-ng/espeak-ng/blob/master/docs/languages.md
            phoneme_set (str, optional): "std" (default) or "ph66". "std" phonemizes with
                ZerZabar and decodes with the p4mbfa checkpoint of the language's group, or
                mbfa-english for English; "ph66" phonemizes with espeak-ng and decodes with a p3cupe checkpoint:
                CUPE-3-en for English, CUPE-3-mls7 for every other language. Left unset
                with a `ckpt_path` or `model_name`, it is whatever that checkpoint is.
                A language the std set cannot serve raises rather than falling back, because
                the two sets' ids and output keys differ.
            ckpt_path (str, optional): Direct path to a model of either family on disk: a
                release directory (config.json + model.safetensors) or a training checkpoint
                file. Highest priority - overrides both `preset` and `model_name` - and
                decides the phoneme set by itself. A p4mbfa model also fixes the language
                group, so `lang` must be a language of that group.
            g2p_model_dir (str, optional): A local folder of ZerZabar G2P models. Default:
                $ZERZABAR_MODELS, else they are downloaded from the Hugging Face Hub, each the
                first time one of its languages is phonemized (3-100 MB, once).
            g2p_device (str, optional): Device for the G2P model. Default: `device`.
            g2p_cache_size (int, optional): Word readings the G2P remembers. Default 500k;
                0 for no limit.
            g2p_revision (str, optional): Branch, tag or commit of the G2P models on the Hub.
                Default: $ZERZABAR_REVISION, else the newest ("main").
            pins (optional): std only. Your own pronunciations, used before anything else: a
                dict `{word: ipa}` for the aligner's language, a dict `{lang: {word: ipa}}`,
                the path of a pin file (tab-separated: language, word, IPA), or a list of
                these. See also `pin()` and `unpin()`.
            use_dictionary (bool): std only. Look words up in the language's pronunciation
                dictionary before asking the neural model. False = the neural model only.
            g2p_rules (bool): std only. Read acronyms, possessives and hyphenated words by
                rule.
            choose_readings (bool): std only. Where the G2P lists more than one reading of
                a word (a heteronym: "the record" / "to record"), align each and keep the one
                the audio fits best; the segment's `heteronyms` says which was chosen. False =
                the G2P's first reading. A reading fixed in the text (`record^2`) is kept.
            punctuation_sil (bool): std only. Write a silence where the text has pause
                punctuation, as ph66 always does. On by default: without one, a pause has
                nowhere to go and the phone next to it swallows it. The aligner may skip any
                silence at no cost, so this only offers the path somewhere to put a pause.
                The p4mbfa models were trained without these silences, and the paper's
                benchmarks were run with False.
            duration_max (float): Padding width of a batch, in seconds (default 30). It is NOT a
                limit on audio length: audio passed to `process_segments` is never trimmed or
                rejected for being longer than this. It only decides how each segment is run,
                by the segment's own length (`end - start`), not the length of the file:

                - Up to `duration_max`: aligned in batches of up to `batch_size` (an argument
                  of `process_segments`), each segment padded with zeros to `duration_max`.
                - Longer than `duration_max`: aligned whole, on its own and without padding
                  (`align_segment_whole`). It adds no padding to the other segments. Its
                  Viterbi runs in one pass up to the decoder's `long_window_s` (300 s), and
                  above that in windows of at most 300 s, cut only in a pause between words
                  (`segmental/longform.py`). The output looks the same either way.

                Effect on memory:

                - Network (GPU memory, or RAM when `device="cpu"`): a batch grows with
                  `batch_size * duration_max`, however short its segments are. A longer
                  segment runs as a batch of one, so it grows with its own length.
                - Viterbi (always on the CPU, so RAM, even when the network is on a GPU):
                  grows with frames * target positions (phones plus optional silences), so
                  twice the audio with twice the text needs about 4 times as much. The
                  300 s window caps this for one long segment: about 2.1 GB of RAM in total
                  with CUPE-3-en and 3.7 GB with mbfa-latin at 300 s, network on the CPU
                  included. Beyond it, RAM grows only slowly with the length
                  (35 min: 4.2 GB with CUPE-3-en, 6.4 GB with mbfa-latin).
                  In a batch it also grows with the number of segments and follows the
                  longest one (not the padding) and the most positions.
                - Waveforms (RAM): every segment in a `process_segments` call, long ones
                  included, also gets a temporary copy `duration_max` wide, and all of them
                  are held at once: about 64 KB per second of `duration_max` per segment,
                  or 1.9 MB each at 30. `batch_size` does not change this. For a long
                  segment the copy is cut short, but it is not what gets aligned.

                Do not raise `duration_max` to fit a long recording: long segments already
                work, and raising it pads every shorter segment and can put several long
                ones in one batch. Lower it (e.g. 10) when most segments are short; this
                saves memory and is faster. If GPU memory runs out on short segments, lower
                `duration_max` or `batch_size`. If RAM runs out on long segments, lower
                `n_jobs` if it is above 1, since several long segments can then be in the
                Viterbi at once, or lower `decoder={"long_window_s": ...}`.
            device (str): "cpu", "cuda", "mps", or "auto" to detect.
            boundary_bonus_weight (float or None): Weight, in nats per standard deviation, on
                the log-mel acoustic-change bonus added to every phone-onset transition inside
                the Viterbi. `None` (default) uses the phoneme set's default
                (`presets.DECODER_DEFAULTS`): 15 for every model. 0 turns the bonus off.

                Boundary F1@25 with W = 33, TIMIT (1,000 clips) / Buckeye (10 recordings):

                                      bonus 0       bonus 15      bonus 30
                    CUPE-3-en       74.6 / 77.2   76.7 / 75.2   76.6 / 73.9
                    mbfa-latin      67.0 / 68.2   72.4 / 69.7   72.9 / 69.6

                On read speech the bonus wins on every model, most at 10 ms. Scored per phone
                ONSET it loses about five points, because it drags stop onsets onto the burst
                and pulls vowel onsets early. On conversational speech the ph66 models score
                higher with less of it, while the std models barely move. It also keeps onsets
                anchored to the audio when the transcript is wrong. The default, 15, is set for
                conversational speech; 30 is within half a point on read speech and holds up a
                little better under transcript errors. Try 0 when each phone's own onset is
                what matters.
            boundary_contrast_frames (int or None): W, the moving-average window, in 5 ms
                frames, that the bonus's acoustic change is measured against. `None` (default)
                uses the phoneme set's default, 33 (165 ms). The released checkpoints were
                trained with 17. Has no effect when the bonus is 0.
            sub_frame_onsets (bool): Place each onset at the interpolated crossing of the two
                neighbouring posteriors instead of on the 5 ms frame grid. This is the readout
                the loss was shaped for; `False` gives plain frame indices.
            min_phone_frames (int or None): Shortest phone the aligner may produce, in 5 ms
                frames. `None` (default) takes the checkpoint's own training value, which is
                what its targets were built with. A clip whose text will not fit at this floor
                gets a shorter one automatically rather than losing its alignment.
            soft_phone_frames (int or None): Frames above `min_phone_frames` that a phone may
                give up, at a cost each - the soft half of the duration prior. `None` takes
                the checkpoint's value.
            bad_confidence_threshold (float): Share of low-confidence phonemes above which a
                segment is flagged (`coverage_analysis["bad_alignment"]`). 1 disables it.
            low_confidence_level (float or None): Confidence below which a phoneme counts
                towards that share. `None` (default) takes the loaded model family's own
                level, because the two are not on one scale: 0.2 for the CUPE-3 (p3cupe)
                models and 0.1 for the mbfa (p4mbfa) ones. These models' loss deliberately
                does not saturate, so a well-placed phone reads far below 1.0 in both.
            warn_level (int): 0 = nothing is printed, a first-time download included.
                1 (default) = warnings, and one line when a model is downloaded. 2 = also
                download progress bars and informational output (resolved geometry, decoder
                settings, coverage details). Errors are raised as exceptions regardless.
            n_jobs (int): Worker processes for the Viterbi of `process_segments` (and so of
                `process_sentences_batch` and `process_srt_file`). 1 (default) runs everything
                in this process. Above 1, each batch's Viterbi is handed to a pool while this
                process runs the model on the next batch, and segments longer than
                `duration_max` are decoded in the pool too. The
                workers load no model - only the decoder - and give the same timestamps as
                `n_jobs=1`. It pays off only when one call holds more segments than
                `batch_size`, or several long ones. -1 uses every CPU. Workers are started with
                "spawn", so a script that sets this must keep its top-level code under
                `if __name__ == "__main__":`. The pool starts on first use; `close()` stops it.
            decoder (dict): decoder settings to put over the defaults
                (`presets.DECODER_DEFAULTS` on top of the checkpoint's own), e.g.
                `{"word_sil": False}` to offer a SIL only at punctuation, as 2.0.x did. Keys:
                min_phone_frames, soft_phone_frames, soft_frame_cost, sil_skippable,
                optional_sil, class_prior_norm, boundary_bonus_weight,
                boundary_contrast_frames, the pause/non-speech keys listed in `presets.py`,
                the VAD's strengths (`vad_noise_weight`, `vad_noise_threshold`,
                `vad_trail_ms`, `vad_trail_threshold`, `vad_breath_prob`,
                `vad_breath_min_ms`; switch it with the `vad*` arguments below),
                and for long segments `long_window_s` (300; None = always one pass) and
                `break_conf` (the confidence a cut needs, per model family). The dedicated arguments above win over this.
            fill_nonspeech (bool): label every stretch of the segment no phone of the text
                covers - before the first phone, after the last, the pauses between words -
                as `SIL` or `noise` (breath, clicks), from the audio's energy. These entries
                are `inserted: True` with `target_seq_idx: -1` and belong to no word, the way
                the web editor marks inserted tokens. False leaves those stretches as gaps.
            vad (bool): use the VAD (`bournemouth_aligner.huffvad`), a small packaged model
                that tells speech from silence, breath and other noise, run on each segment's
                audio. False switches off everything below and the VAD is not run.
            vad_noise (bool): keep the text's phones off frames the VAD calls non-speech, so a
                breath or a click does not pull a phone onto it. On by default.
            vad_trails (bool): after decoding, let a phone that ends at a pause grow over the
                speech the VAD still hears right after it (a soft final consonant, a trailing
                edge), at most `vad_trail_ms` (500 ms). Onsets never move. On by default.
            vad_breath (bool): label the stretches of a pause the VAD calls breath as `breath`
                entries (`inserted: True`, `auto: "breath"`). Off by default.
                `set_vad()` changes these switches later, without reloading the model.

        Parameter priority (highest to lowest): `ckpt_path`, `model_name`, `preset`.

        Examples:
            aligner = BFA(preset="de")
            aligner = BFA(preset="de", phoneme_set="ph66")
            aligner = BFA(model_name="mbfa-latin-benchmark")
            aligner = BFA(ckpt_path="path/to/mbfa-cjk", lang="zh")
            aligner = BFA(preset="en-us", vad_breath=True)       # also label breath
            aligner = BFA(preset="en-us", vad=False)             # no VAD, as 2.1
        """
        # Set first, so load_model and the geometry resolution can report through _info/_warn.
        self.warn_level = int(warn_level)
        if device == "auto":
            device = detect_device_automatically()
        self.device = device
        self.extractor = None                   # set by load_model()
        self.lang = lang
        # True until an explicit language is given: only then may a preset choose it.
        self._lang_is_default = (not lang) or lang == _presets.DEFAULT_LANG
        self.resampler_sample_rate = 16000
        self.sample_rate = 16000                # both model families are trained at 16 kHz
        self.ph_seq_min = 1

        self.seg_duration_min = 0.05            # seconds
        self.seg_duration_min_samples = int(self.seg_duration_min * self.resampler_sample_rate)
        self.seg_duration_max = duration_max
        self.wav_len_max = int(self.seg_duration_max * self.resampler_sample_rate)

        # --- phoneme set ------------------------------------------------------------------
        # What the caller ASKED for, or None. The set actually in use (`self.phoneme_set`) is
        # settled by `load_model`, because a checkpoint path decides it on its own.
        self._requested_set = (None if phoneme_set is None
                               else _presets.resolve_phoneme_set(phoneme_set))
        self._g2p_options = dict(device=g2p_device or device, model_dir=g2p_model_dir,
                                 cache_size=g2p_cache_size, revision=g2p_revision, pins=pins,
                                 use_dictionary=use_dictionary, rules=g2p_rules,
                                 punctuation_sil=punctuation_sil)
        self.choose_readings = bool(choose_readings)
        self.phoneme_set = None
        self.phonemizer = None
        self.inventory = None

        # --- decoder settings -------------------------------------------------------------
        # `min_phone_frames` / `soft_phone_frames` default to the checkpoint's own training
        # values: the posteriors were shaped by targets built with that topology, so decoding
        # with a different one decodes a model that was never trained.
        self.sub_frame_onsets = bool(sub_frame_onsets)
        self._bonus_weight_override = boundary_bonus_weight
        self._min_phone_frames_override = min_phone_frames
        self._soft_phone_frames_override = soft_phone_frames
        self._contrast_frames_override = boundary_contrast_frames
        self._decoder_overrides = dict(decoder or {})
        if "vad_breath" in self._decoder_overrides:
            raise ValueError("breath labels are switched with BFA(vad_breath=True) or "
                             "set_vad(breath=True), not through decoder=")
        self._vad_switches = {"vad": bool(vad), "noise": bool(vad_noise),
                              "trails": bool(vad_trails), "breath": bool(vad_breath)}
        self.fill_nonspeech = bool(fill_nonspeech)
        self.boundary_bonus_weight = float(boundary_bonus_weight or 0.0)
        self.bad_confidence_threshold = bad_confidence_threshold
        # Settled by `load_model`: the family's own level unless one was given here.
        self._low_confidence_override = low_confidence_level
        self.low_confidence_level = low_confidence_level

        # --- parallel Viterbi (segmental/parallel.py) -------------------------------------
        self.n_jobs = n_jobs
        self._viterbi_pool = None               # started by _get_viterbi_pool() on first use

        if preset is not None or model_name is not None or ckpt_path is not None:
            self.load_model(preset=preset, model_name=model_name, ckpt_path=ckpt_path)
        else:
            # No model yet: phonemization still works, in the set that was asked for.
            phoneme_set = self._requested_set or _presets.DEFAULT_PHONEME_SET
            self._set_phonemizer(phoneme_set, self._resolve_lang(phoneme_set, self.lang))

        self.default_resampler = torchaudio.transforms.Resample(
            orig_freq=self.resampler_sample_rate,
            new_freq=self.resampler_sample_rate,
            lowpass_filter_width=64,
            rolloff=0.9475937167399596,
            resampling_method="sinc_interp_kaiser",
            beta=14.769656459379492,
        )
        self.reset_counters()

    # ======================================================================================
    # Setup
    # ======================================================================================

    @property
    def warn_level(self):
        return self._warn_level

    @warn_level.setter
    def warn_level(self, level):
        # The phonemizer prints on its own behalf (the G2P's one-off download, an unmapped
        # phoneme), so a level changed after construction has to reach it too.
        self._warn_level = int(level)
        if getattr(self, 'phonemizer', None) is not None:
            self.phonemizer.verbose = self._warn_level

    @property
    def n_jobs(self):
        return self._n_jobs

    @n_jobs.setter
    def n_jobs(self, n):
        n = 1 if n is None else int(n)
        if n == -1:
            n = os.cpu_count() or 1
        if n < 1:
            raise ValueError(f"n_jobs must be >= 1, or -1 for every CPU; got {n}")
        self._n_jobs = n

    def _get_viterbi_pool(self):
        """The worker pool for the Viterbi, (re)started to match `n_jobs`. None when serial."""
        if self.n_jobs <= 1:
            return None
        pool = self._viterbi_pool
        if pool is None or pool.n_jobs != self.n_jobs:
            if pool is not None:
                pool.close()
            from .segmental.parallel import ViterbiPool
            self._viterbi_pool = ViterbiPool(self.n_jobs)
        return self._viterbi_pool

    def close(self):
        """Stop the Viterbi worker pool, if `n_jobs > 1` started one. The aligner stays usable;
        the next call that needs the pool starts it again."""
        if getattr(self, '_viterbi_pool', None) is not None:
            self._viterbi_pool.close()
            self._viterbi_pool = None

    def _info(self, msg):
        """Informational output - resolved geometry, decoder settings. `warn_level >= 2`."""
        if getattr(self, 'warn_level', 1) >= 2:
            print(msg)

    def _warn(self, msg):
        """A condition the caller should know about that does not stop the run. `>= 1`."""
        if getattr(self, 'warn_level', 1) >= 1:
            print(f"WARN: {msg}")

    def _resolve_lang(self, phoneme_set, lang):
        """
        A language code as the phoneme set's own phonemizer spells it: canonical BCP 47 for
        std ("en-us" -> "en", "cmn" -> "zh"), untouched for ph66, whose codes are espeak-ng's.
        """
        if phoneme_set != "std":
            return lang
        code, note = _presets.normalize_std_lang(lang)
        if note:
            self._warn(note)
        return code

    def _set_phonemizer(self, phoneme_set, lang, lang_group=None):
        """Build (or retarget) the phonemizer and adopt its label space. `lang_group`, the
        loaded model's, decides the token list of a 'rare' language, and of any language if
        it is the fallback model's."""
        if self.phonemizer is None or phoneme_set != self.phoneme_set:
            self.phonemizer = make_phonemizer(phoneme_set, lang, verbose=self.warn_level,
                                              lang_group=lang_group, **self._g2p_options)
        elif phoneme_set == "std":
            if lang != self.lang or lang_group not in (None, self.phonemizer.lang_group):
                self.phonemizer.set_backend(lang, lang_group)
        elif lang != self.lang:
            self.phonemizer.set_backend(language=lang)
        self.phoneme_set = phoneme_set
        self.lang = lang
        self._setup_labels()

    def _setup_labels(self):
        """Label inventory and the special class ids, from the phonemizer's inventory."""
        inv = self.inventory = self.phonemizer.inventory
        self.phonemes_key = inv.phonemes_key
        self.phoneme_groups_key = inv.groups_key

        self.phoneme_id_to_label = inv.id_to_label
        self.phoneme_label_to_id = inv.label_to_id
        self.group_id_to_label = inv.group_id_to_label
        self.group_label_to_id = inv.group_label_to_id
        self.phoneme_id_to_group_id = inv.phoneme_id_to_group_id

        # Silence is the one class the decoder treats specially (it pads an optional one onto
        # both ends and may skip any it meets), so it has to be the id the model was trained
        # with: 0 in ph66, 1 in every std language group.
        self.silence_class = inv.sil_id
        self.silence_group = inv.sil_group
        # Filler for ragged batches, never a target: ph66's unused 'noise' slot, std's
        # '<blank>'. NOT 'noise' in std, where that is a real label the G2P can produce.
        self.pad_class = inv.pad_id
        self.pad_group = inv.pad_group
        # Sonorant / fricative / other per class, for the decoder's energy term.
        self.class_kinds = _class_kinds(inv.id_to_label, len(inv.id_to_label))

    def reset_counters(self):
        """Reset the alignment statistics counters. For debugging and reporting only."""
        self.total_segments_processed = 0
        self.total_segments_bad = 0
        self.total_segments_failed = 0
        self.total_phonemes_aligned = 0
        self.total_phonemes_target = 0
        self.total_phonemes_missed = 0
        self.perfect_matches = 0

    def load_model(self, preset="en-us", model_name=None, ckpt_path=None):
        """
        Load a model and adopt its phoneme set, geometry and decoder settings.

        Priority: `ckpt_path`, then `model_name`, then `preset`. Whichever names the model,
        the preset still supplies the LANGUAGE as long as none was given explicitly.

        `model_name` is a published model ('mbfa-latin', 'CUPE-3-mls7', or a full Hub
        repository id), downloaded on first use; `ckpt_path` is a release directory or a
        training checkpoint file on disk.

        The model has the last word on the phoneme set: a p3cupe one is ph66 and a p4mbfa one
        is std, whatever the default is. Asking for one set by name and handing over a model
        of the other raises.
        """

        want_set = self._requested_set
        lang = self.lang

        if ckpt_path is None and model_name is None:
            phoneme_set = want_set or _presets.DEFAULT_PHONEME_SET
            if phoneme_set == "std":
                asked = preset if (preset and self._lang_is_default) else lang
                model_name, lang, _group, note = _presets.get_std_preset(asked)
                if note:
                    self._warn(note)
            else:
                # The LANGUAGE picks the ph66 model (English, or English + 7), so an explicit
                # `lang=` decides it just as a preset does.
                asked = preset if (preset and self._lang_is_default) else lang
                model_name, lang, note = _presets.get_preset(preset=asked, lang=asked)
                if note:
                    self._warn(note)
        elif preset and self._lang_is_default:
            lang = preset

        if ckpt_path is None:
            # On disk first ($BFA_MODEL_DIR, ./models), then the Hub cache, then the Hub.
            ckpt_path = hub.resolve_model(model_name, verbose=self.warn_level)
        elif not os.path.exists(ckpt_path):
            raise FileNotFoundError(
                f"ckpt_path {ckpt_path!r} does not exist. It takes a release directory "
                f"(config.json + model.safetensors) or a training checkpoint file; a "
                f"published model is named with model_name=, e.g. 'mbfa-latin'.")
        shown = model_name if model_name and not os.path.exists(model_name) \
            else os.path.basename(os.path.normpath(ckpt_path))

        extractor = load_extractor(ckpt_path, device=self.device,
                                   sample_rate=self.resampler_sample_rate,
                                   verbose=self.warn_level)
        phoneme_set = _presets.SET_OF_FAMILY[extractor.family]
        if want_set is not None and want_set != phoneme_set:
            raise ValueError(
                f"phoneme_set='{want_set}' was asked for, but {shown} is a "
                f"{extractor.family} model, which decodes the '{phoneme_set}' set. Drop "
                f"`phoneme_set` to use it as it is, or pass a "
                f"{_presets.FAMILY_OF_SET[want_set]} model.")

        self._set_phonemizer(phoneme_set, self._resolve_lang(phoneme_set, lang),
                             getattr(extractor, "lang_group", None))
        # Before the extractor is adopted: a checkpoint whose head does not emit this
        # inventory would align without error and return nonsense.
        extractor.check_inventory(self.inventory)
        self.extractor = extractor

        # Geometry comes from the checkpoint, never from a constant here.
        self.sample_rate = self.extractor.sample_rate
        self.window_size_ms = self.extractor.window_size_ms
        self.stride_ms = self.extractor.stride_ms
        self.frame_stride_wav = self.extractor.frame_stride_samples
        self.ms_per_frame = self.extractor.ms_per_frame
        self.frames_per_window = self.extractor.frames_per_window
        self._resolve_decoder()
        self.low_confidence_level = float(
            self.extractor.low_confidence_level if self._low_confidence_override is None
            else self._low_confidence_override)

        self._info(f"BFA: {self.extractor.family} model {shown}, "
                   f"phoneme set {self.inventory.name}, language {self.lang}")
        self._info(f"BFA geometry: window {self.window_size_ms:g} ms, stride "
                   f"{self.stride_ms:g} ms = {self.extractor.stride_frames} frames, frame "
                   f"stride {self.frame_stride_wav} samples ({self.ms_per_frame:g} ms/frame), "
                   f"{self.extractor.classes_dim} classes")
        return self.extractor

    def _resolve_decoder(self):
        """
        Settle the decoder: the checkpoint's training values, then the phoneme set's
        defaults (`presets.DECODER_DEFAULTS`), then any explicit constructor override.
        """
        hp = dict(self.extractor.decoder_hp)
        hp.update(_presets.decoder_defaults(self.phoneme_set))
        unknown = set(self._decoder_overrides) - set(hp)
        if unknown:
            raise ValueError(f"unknown decoder setting(s) {sorted(unknown)}; known: "
                             f"{sorted(hp)}")
        hp.update(self._decoder_overrides)
        if self._min_phone_frames_override is not None:
            hp['min_phone_frames'] = int(self._min_phone_frames_override)
        if self._soft_phone_frames_override is not None:
            hp['soft_phone_frames'] = int(self._soft_phone_frames_override)
        if self._bonus_weight_override is not None:
            hp['boundary_bonus_weight'] = float(self._bonus_weight_override)
        if self._contrast_frames_override is not None:
            hp['boundary_contrast_frames'] = int(self._contrast_frames_override)
        self.decoder_hp = hp
        # The strengths the VAD switches turn on; a switch that is off sets its strength to 0.
        self._vad_strengths = {k: hp[k] for k in ('vad_noise_weight', 'vad_trail_ms')}
        self._apply_vad_switches()
        self.min_phone_frames = int(hp['min_phone_frames'])
        self.soft_phone_frames = int(hp['soft_phone_frames'])
        self.boundary_bonus_weight = float(hp['boundary_bonus_weight'])
        self._info(
            f"decoder: min {self.min_phone_frames} + {self.soft_phone_frames} soft frames "
            f"({self.min_phone_frames * self.ms_per_frame:g} ms minimum phone), "
            f"sil_skippable={hp['sil_skippable']}, class_prior_norm={hp['class_prior_norm']}, "
            f"onset bonus {self.boundary_bonus_weight:g} "
            f"({self.extractor.flux_source} flux, contrast window "
            f"{hp['boundary_contrast_frames']} frames), "
            f"sub-frame onsets {'on' if self.sub_frame_onsets else 'off'}")
        self._info(
            f"decoder pauses: bonus cap {hp['boundary_bonus_cap']}, prior scale "
            f"{hp['class_prior_scale']:g}, word SIL {'on' if hp['word_sil'] else 'off'} "
            f"(soft min {hp['word_sil_frames']} frames), SIL entry bonus "
            f"{'on' if hp['sil_bonus'] else 'off'}, energy weight {hp['energy_weight']:g} "
            f"below -{hp['energy_db']:g} dB, filler "
            f"{'off' if hp['filler_penalty'] is None else hp['filler_penalty']}")
        self._info(f"VAD: {self.vad_settings()}")

    def set_vad(self, vad=None, noise=None, trails=None, breath=None):
        """
        Switch the VAD, or one of its parts, on or off for the next calls, without reloading.
        None leaves a switch as it is. The same switches as `BFA(vad=..., vad_noise=...,
        vad_trails=..., vad_breath=...)`; their strengths stay what `decoder=` set.

            aligner.set_vad(breath=True)     # also label breath from now on
            aligner.set_vad(False)           # no VAD at all
        """
        for key, value in (("vad", vad), ("noise", noise), ("trails", trails),
                           ("breath", breath)):
            if value is not None:
                self._vad_switches[key] = bool(value)
        if self.extractor is not None:
            self._apply_vad_switches()

    def vad_settings(self):
        """What the VAD does now: `{"vad": bool, "noise": bool, "trails": bool, "breath": bool}`."""
        if self.extractor is None:
            sw = self._vad_switches
            return {"vad": sw["vad"], **{k: sw["vad"] and sw[k]
                                         for k in ("noise", "trails", "breath")}}
        hp = self.decoder_hp
        out = {"noise": bool(hp['vad_noise_weight']), "trails": bool(hp['vad_trail_ms']),
               "breath": bool(hp['vad_breath'])}
        return {"vad": any(out.values()), **out}

    def _apply_vad_switches(self):
        """The `vad*` switches onto `decoder_hp`: on = the resolved strength, off = 0."""
        sw, hp = self._vad_switches, self.decoder_hp
        on = sw["vad"]
        hp['vad_noise_weight'] = (self._vad_strengths['vad_noise_weight']
                                  if on and sw["noise"] else 0.0)
        hp['vad_trail_ms'] = self._vad_strengths['vad_trail_ms'] if on and sw["trails"] else 0.0
        hp['vad_breath'] = bool(on and sw["breath"])

    def download_model(self, model_name=None, local_dir=None):
        """
        Resolve a model name to a path on disk, downloading it if needed.

        Looks on disk first (`hub.model_search_dirs`: $BFA_MODEL_DIR, then `./models`), then
        fetches `config.json` + `model.safetensors` from the model's Hugging Face repository.

        Args:
            model_name (str): a published model ('mbfa-latin', 'CUPE-3-en', ...) or a full
                repository id. Defaults to the current phoneme set's model for the current
                language.
            local_dir (str, optional): download into this directory instead of the
                huggingface_hub cache.
        """
        phoneme_set = self.phoneme_set or self._requested_set or _presets.DEFAULT_PHONEME_SET
        if model_name is None:
            model_name = (_presets.get_std_preset(self.lang)[0] if phoneme_set == "std"
                          else _presets.ph66_model(self.lang))
        path = hub.resolve_model(model_name, local_dir=local_dir, verbose=self.warn_level)
        self._info(f"Model available at: {path}")
        return path

    # ======================================================================================
    # Audio
    # ======================================================================================

    @torch.no_grad()
    def chop_wav(self, wav, start_frame, end_frame):
        """
        Cut one segment out of a clip, RMS-normalise it, and make it exactly `duration_max` long:
        padded if shorter, CUT if longer. `process_segments` never aligns the cut version (see
        `align_segment_whole`), but code that calls this directly loses the rest of the audio.
        """
        num_frames = (end_frame - start_frame) if (end_frame != -1) else -1

        if num_frames < self.seg_duration_min_samples:
            self._warn(f"segment too short: {num_frames} samples, minimum is "
                       f"{self.seg_duration_min_samples}")
            return None, None, -1

        wav = wav[:, start_frame:end_frame]
        assert (wav.shape[1] <= num_frames) or (num_frames == -1)
        if wav.shape[1] < self.seg_duration_min_samples:
            self._warn(f"segment audio too small: {tuple(wav.shape)} for "
                       f"[{start_frame}, {end_frame})")
            return None, None, -2

        wav = self._rms_normalize(wav.mean(dim=0))
        wav_len = wav.shape[0]
        if wav_len > self.wav_len_max:
            wav = wav[:self.wav_len_max]
            wav_len = wav.shape[0]
        else:
            wav = torch.nn.functional.pad(wav, (0, self.wav_len_max - wav_len), 'constant', 0)
        return wav, wav_len, 0

    @staticmethod
    def _rms_normalize(audio):
        """RMS normalise. The model is trained on RMS-normalised audio; this is not optional."""
        rms = torch.sqrt(torch.mean(audio ** 2))
        if rms > 0:
            audio = audio / rms
        return audio

    def load_audio(self, audio, sr=None):
        """Load a file (or take a tensor) and resample it to the model's 16 kHz."""
        if isinstance(audio, str):
            wav, sr = read_audio(audio)
        elif isinstance(audio, torch.Tensor):
            if sr is None:
                raise ValueError("Sample rate 'sr' must be provided when passing a tensor.")
            wav = audio
        else:
            raise ValueError("Invalid audio input type.")

        if sr != self.resampler_sample_rate:
            assert wav.shape[1] > 0, "Audio data is empty"
            custom_resampler = torchaudio.transforms.Resample(
                orig_freq=sr,
                new_freq=self.resampler_sample_rate,
                lowpass_filter_width=64,
                rolloff=0.9475937167399596,
                resampling_method="sinc_interp_kaiser",
                beta=14.769656459379492,
            )
            return custom_resampler(wav)
        return self.default_resampler(wav)

    @torch.no_grad()
    def frame_posteriors(self, audio_wav, start_sec=0.0, end_sec=None):
        """
        The model's per-frame posteriors over one span of audio, without aligning anything.

        The span is prepared as an aligned segment is (mono, RMS-normalised over the span), so
        a phone's peak posterior here reproduces the `confidence` the aligner reports for it
        (`utils._calculate_confidences`): the max over frames `[floor(start), ceil(end))` of
        the phone's own id, with frame `t` at `start_sec + t * ms_per_frame`.

        Args:
            audio_wav: waveform tensor `(channels, samples)` or `(samples,)` at 16 kHz, as
                returned by `load_audio`.
            start_sec, end_sec: the span, in seconds. `end_sec=None` runs to the end.

        Returns:
            dict: `phoneme` - float tensor [T, n_classes], probabilities;
                  `tone` - [T, n_tones] for a model with a tone head, else None;
                  `start_sec` - the span's actual start (snapped to a sample);
                  `ms_per_frame` - the frame stride.
        """
        assert self.extractor is not None, "No model loaded. Use load_model() first."
        sr = self.resampler_sample_rate
        wav = audio_wav.float()
        if wav.dim() == 2:
            wav = wav.mean(dim=0)
        a = max(0, int(round(start_sec * sr)))
        b = wav.shape[0] if end_sec is None else min(wav.shape[0], int(round(end_sec * sr)))
        span = self._rms_normalize(wav[a:b])
        out = self.extractor.encode_clip(span.unsqueeze(0))
        n = int(self.extractor.spectral_lengths([span.shape[0]])[0])
        n = min(n, out['ph'].shape[1])
        phoneme = F.softmax(out['ph'][0, :n].float(), dim=-1).cpu()
        tone = (F.softmax(out['tone'][0, :n].float(), dim=-1).cpu()
                if out.get('tone') is not None else None)
        return {"phoneme": phoneme, "tone": tone, "start_sec": a / sr,
                "ms_per_frame": float(self.extractor.ms_per_frame)}

    # ======================================================================================
    # Model + decoder
    # ======================================================================================

    def _model_prediction_batch(self, audio_batch, wav_lens, extract_embeddings=False):
        """
        Run a batch of waveforms through the loaded model.

        Returns:
            (logits_class, logits_group, embeddings|None, spectral_lens, flux|None)
        """
        if audio_batch.dim() == 1:
            audio_batch = audio_batch.unsqueeze(0)

        out = self.extractor.encode_clip(
            audio_batch, return_embeddings=extract_embeddings,
            return_flux=bool(self.boundary_bonus_weight))

        spectral_lens = self.extractor.spectral_lengths(wav_lens)
        spectral_lens = spectral_lens.clamp(max=out['ph'].shape[1])
        return out['ph'], out['group'], out['emb'], spectral_lens, out['flux']

    def _framestamps_from_alignment(self, aligned, n_targets):
        """
        One clip's `segmental.align_batch` result -> `(phoneme_id, start_frame, end_frame,
        target_idx)` tuples, one per target the path actually visited.

        Frames are FLOATS when `sub_frame_onsets` is on: the onset is the interpolated crossing
        of two posteriors, which is the quantity the model was trained to place, and rounding
        it to the 5 ms grid here would throw that away before `convert_to_ms` ever sees it.

        A phone ends where the next VISITED phone starts, so the segmentation is gap-free by
        construction - there is no blank run between phones to extend into. The optional SIL
        pads carry a `target_idx` of -1 and are dropped: they are not in the caller's sequence,
        but they still bound the neighbours that are.
        """
        if not aligned:
            return []
        onsets, used = aligned['onsets'], aligned['used']
        phones, target_idx = aligned['phones'], aligned['target_idx']
        n_frames = float(aligned['n_frames'])

        visited = [i for i in range(len(phones)) if used[i]]
        stamps = []
        for k, i in enumerate(visited):
            start = min(max(float(onsets[i]), 0.0), n_frames)
            end = float(onsets[visited[k + 1]]) if k + 1 < len(visited) else n_frames
            end = min(max(end, start + 1.0), n_frames)
            ti = int(target_idx[i])
            if 0 <= ti < n_targets:
                stamps.append((int(phones[i]), start, end, ti))
        return stamps

    def _align_kwargs(self):
        """`align_batch`'s decoder settings, as the aligner is configured now."""
        hp = self.decoder_hp
        return dict(
            min_frames=self.min_phone_frames, soft_frames=self.soft_phone_frames,
            soft_cost=hp['soft_frame_cost'], sil_skippable=hp['sil_skippable'],
            optional_sil=hp['optional_sil'], class_prior_norm=hp['class_prior_norm'],
            sil_class=self.silence_class, bonus_weight=self.boundary_bonus_weight,
            contrast_frames=hp['boundary_contrast_frames'], sub_frame=self.sub_frame_onsets,
            bonus_cap=hp['boundary_bonus_cap'], prior_scale=float(hp['class_prior_scale']),
            word_sil_frames=int(hp['word_sil_frames']), sil_bonus=bool(hp['sil_bonus']),
            word_sil_cost=float(hp['word_sil_cost']),
            energy_mask=_energy_depths(self.class_kinds, float(hp['energy_db']),
                                       hp['energy_db_fric']),
            energy_weight=float(hp['energy_weight']),
            energy_db=float(hp['energy_db']), filler_penalty=hp['filler_penalty'],
            filler_db=float(hp['filler_db']),
            click_penalty=float(hp['click_penalty'] or 0.0),
            voicing_weight=float(hp['voicing_weight']),
            voicing_threshold=float(hp['voicing_threshold']),
            vad_weight=float(hp.get('vad_noise_weight') or 0.0),
            vad_threshold=float(hp.get('vad_noise_threshold') or 0.0),
            # Long segments in windows (segmental/longform.py); None = one pass.
            window=(int(round(float(hp['long_window_s']) * 1000.0 / self.ms_per_frame))
                    if hp.get('long_window_s') and hp.get('break_conf') is not None else None),
            break_conf=hp.get('break_conf'), frame_rate=1000.0 / self.ms_per_frame)

    def _decode_batch(self, log_probs, ph_seqs, ph_seq_lens, spectral_lens, flux=None,
                      energy=None, sil_after=None, clicks=None, voicing=None, vad=None):
        """
        Force-align a batch and return framestamps per clip.

        Raises:
            ValueError: when a clip's sequence cannot be fitted into its frames even at one
                frame per phone.
        """
        aligned = align_batch(log_probs, ph_seqs, ph_seq_lens, spectral_lens, flux=flux,
                              energy=energy, sil_after=sil_after, clicks=clicks,
                              voicing=voicing, vad=vad, **self._align_kwargs())
        return self._framestamps_from_batch(aligned, ph_seq_lens, spectral_lens)

    def _framestamps_from_batch(self, aligned, ph_seq_lens, spectral_lens):
        """`align_batch`'s output -> framestamps per clip; raises as `_decode_batch` does."""
        out = []
        for b, entry in enumerate(aligned):
            n_targets = int(ph_seq_lens[b])
            if not entry:
                raise ValueError(
                    f"Audio too short to align: {n_targets} phonemes cannot be fitted into "
                    f"{int(spectral_lens[b])} frames "
                    f"({int(spectral_lens[b]) * self.ms_per_frame / 1000.0:.2f}s).")
            out.append(self._framestamps_from_alignment(entry, n_targets))
        return out

    def _account_targets(self, framestamps, n_targets, debug=False):
        """
        Update the coverage counters and report anything the aligner could not place.

        Forced alignment places every target that is not a skippable SIL, so a miss here is
        almost always a SIL the phonemizer wrote for a comma the speaker did not pause at -
        which is the aligner doing its job, not failing at it. Nothing is inserted to paper
        over it: the caller can see exactly which targets were placed from `target_seq_idx`.
        """
        self.total_phonemes_target += n_targets
        self.total_phonemes_aligned += len(framestamps)

        placed = {int(t[3]) for t in framestamps}
        missing = [i for i in range(n_targets) if i not in placed]
        self.total_phonemes_missed += len(missing)
        if missing and (debug or self.warn_level >= 2):
            labels = [self.phoneme_id_to_label.get(int(t[0]), '?')
                      for t in framestamps]
            print(f"  {len(missing)} of {n_targets} targets not placed "
                  f"(positions {missing[:12]}{'...' if len(missing) > 12 else ''}); "
                  f"{len(labels)} placed")
        return framestamps

    def extract_timestamps_from_segment_batch(self, wavs, wav_lens, phoneme_sequences,
                                              start_offset_times=0, group_sequences=None,
                                              extract_embeddings=True, do_groups=True,
                                              debug=False, word_nums=None):
        """
        Extract phoneme and group timestamps for a batch of audio segments.

        Args:
            wavs: audio tensor [B, samples].
            wav_lens: valid sample count per segment.
            phoneme_sequences: list of phoneme id sequences in the loaded model's own label
                space - ph66 ids, or a language group's local tokens (or a [B, S] tensor
                padded with `self.pad_class`).
            start_offset_times: segment start time(s) in seconds, added to every timestamp.
            group_sequences: matching phoneme-group sequences, or None to derive them.
            extract_embeddings: also return confidence-pooled embeddings per phoneme.
            do_groups: also emit group timestamps.
            debug: print per-segment detail.
            word_nums: word index per phoneme, one list per segment (the phonemizer's
                `word_num`), or None. With the decoder's `word_sil` on, an optional SIL is
                offered at every word boundary.

        Returns:
            (timestamp_dicts, pooled_phoneme_embeddings, pooled_group_embeddings) where each
            timestamp dict has 'phoneme_timestamps' and 'group_timestamps' as 7-tuples
            `(id, start_frame, end_frame, target_idx, confidence, start_ms, end_ms)`.
        """
        st = self._forward_batch(wavs, wav_lens, phoneme_sequences, group_sequences,
                                 extract_embeddings, word_nums=word_nums)
        frame_phonemes = self._decode_batch(st['log_probs_p'], st['ph_seqs'],
                                            st['ph_seq_lens_t'], st['spectral_lens'],
                                            flux=st['flux'], energy=st['energy'],
                                            sil_after=st['sil_after'], clicks=st['clicks'],
                                            voicing=st['voicing'], vad=st['vad'])
        return self._finish_batch(st, frame_phonemes, wav_lens, start_offset_times,
                                  extract_embeddings, do_groups, debug)

    def _forward_batch(self, wavs, wav_lens, phoneme_sequences, group_sequences,
                       extract_embeddings, word_nums=None):
        """
        The first third of `extract_timestamps_from_segment_batch`: pad the sequences, run the
        model, and bring everything the Viterbi and the post-processing read to the CPU.
        """
        assert self.extractor is not None, \
            "No model loaded. Use load_model() before aligning."

        if isinstance(phoneme_sequences, torch.Tensor):
            ph_seq_lens = [(seq != self.pad_class).sum().item() for seq in phoneme_sequences]
        else:
            ph_seq_lens = [len(seq) for seq in phoneme_sequences]
            max_len = max(ph_seq_lens)
            phoneme_sequences = torch.tensor(
                [list(seq) + [self.pad_class] * (max_len - len(seq))
                 for seq in phoneme_sequences], dtype=torch.long)

        if group_sequences is None:
            seq_iter = ([row.tolist() for row in phoneme_sequences]
                        if phoneme_sequences.dim() == 2 else list(phoneme_sequences))
            mapped = [self._map_phonemes_to_groups(seq) for seq in seq_iter]
            max_len = max((m.size(0) for m in mapped), default=0)
            group_sequences = torch.stack([
                F.pad(m, (0, max_len - m.size(0)), value=self.pad_group) for m in mapped
            ], dim=0) if mapped else torch.empty(0, dtype=torch.long)
        elif not isinstance(group_sequences, torch.Tensor):
            max_len = max(len(seq) for seq in group_sequences)
            group_sequences = torch.tensor(
                [list(seq) + [self.pad_group] * (max_len - len(seq))
                 for seq in group_sequences], dtype=torch.long)

        logits_class, logits_group, embeddings, spectral_lens, flux = \
            self._model_prediction_batch(wavs, wav_lens, extract_embeddings)

        # The DP is a python loop over frames on tiny tensors, so it is launch-bound on a GPU:
        # measured 1.8 s on CPU against 5.0 s on CUDA for a 32 s clip, bit-identical. The
        # posteriors move once, here, and everything downstream reads them on the CPU too.
        log_probs_p = F.log_softmax(logits_class.float(), dim=2).cpu()
        log_probs_g = F.log_softmax(logits_group.float(), dim=2).cpu()
        ph_seqs = phoneme_sequences.cpu()
        grp_seqs = group_sequences.cpu()
        ph_seq_lens_t = torch.tensor(ph_seq_lens, dtype=torch.long)
        spectral_lens = spectral_lens.cpu()
        hp = self.decoder_hp
        energy = clicks = None
        if hp['energy_weight'] or hp['filler_penalty'] is not None or hp['click_penalty']:
            energy = frame_energy_db(wavs if wavs.dim() == 2 else wavs.unsqueeze(0), wav_lens,
                                     log_probs_p.shape[1], self.frame_stride_wav)
        voicing = None
        if hp['voicing_weight']:
            voicing = frame_voicing(wavs if wavs.dim() == 2 else wavs.unsqueeze(0), wav_lens,
                                    log_probs_p.shape[1], self.frame_stride_wav)
        if hp['click_penalty']:
            clicks = torch.zeros(energy.shape, dtype=torch.bool)
            for b in range(energy.shape[0]):
                clicks[b] = torch.from_numpy(_nonspeech.click_frames(
                    energy[b].numpy(), int(spectral_lens[b]), self.ms_per_frame,
                    max_level_db=float(hp['click_max_level_db'])))
        vad_lp = vad = None
        if self._vad_needed():
            vad_lp = self._vad_logprobs(wavs if wavs.dim() == 2 else wavs.unsqueeze(0), wav_lens,
                                        log_probs_p.shape[1])
            vad = torch.logsumexp(vad_lp[..., 1:], dim=-1) - vad_lp[..., _huffvad.SPEECH]
            vad[vad_lp.isnan().any(-1)] = 0.0
        sil_after = None
        if hp['word_sil'] and word_nums is not None:
            sil_after = torch.zeros(ph_seqs.shape, dtype=torch.bool)
            for b, wn in enumerate(word_nums):
                flags = word_boundaries(wn)[:ph_seqs.shape[1]]
                if flags:
                    sil_after[b, :len(flags)] = torch.tensor(flags, dtype=torch.bool)
        return dict(log_probs_p=log_probs_p, log_probs_g=log_probs_g, ph_seqs=ph_seqs,
                    grp_seqs=grp_seqs, ph_seq_lens=ph_seq_lens, ph_seq_lens_t=ph_seq_lens_t,
                    spectral_lens=spectral_lens, flux=None if flux is None else flux.cpu(),
                    energy=energy, sil_after=sil_after, clicks=clicks, voicing=voicing,
                    vad=vad, vad_lp=vad_lp, embeddings=(embeddings.cpu() if extract_embeddings and embeddings is not None
                                else None))

    def _vad_needed(self):
        """Whether any decoder setting reads the VAD (`huffvad`), so it is only run then."""
        hp = self.decoder_hp
        return bool(hp.get('vad_noise_weight') or hp.get('vad_trail_ms') or hp.get('vad_breath'))

    def _vad_logprobs(self, wavs, wav_lens, n_frames):
        """
        huffvad's log probabilities for each segment of the batch, [B, n_frames, 4] on the CPU,
        NaN past a segment's end. Each segment is classified on its own audio: its gain does not
        matter, and its frames are the acoustic model's (k covers [5k, 5k + 5) ms).
        """
        dev = wavs.device
        out = torch.full((wavs.shape[0], n_frames, len(_huffvad.CLASSES)), float('nan'))
        for b in range(wavs.shape[0]):
            lp = _huffvad.frame_logprobs(wavs[b, :int(wav_lens[b])], device=dev).float().cpu()
            n = min(n_frames, lp.shape[0])
            out[b, :n] = lp[:n]
        return out

    def _submit_viterbi(self, pool, st):
        """Hand one `_forward_batch` result's Viterbi to the worker pool; returns the future."""
        from .segmental.parallel import pack_job
        return pool.submit(pack_job(st['log_probs_p'], st['ph_seqs'], st['ph_seq_lens_t'],
                                    st['spectral_lens'], st['flux'], energy=st['energy'],
                                    sil_after=st['sil_after'], clicks=st['clicks'],
                                    voicing=st['voicing'], vad=st['vad']),
                           self._align_kwargs())

    def _finish_batch(self, st, frame_phonemes, wav_lens, start_offset_times,
                      extract_embeddings, do_groups, debug):
        """
        The last third of `extract_timestamps_from_segment_batch`: framestamps -> timestamps
        with confidences, the coverage counters, and the pooled embeddings.
        """
        log_probs_p, log_probs_g = st['log_probs_p'], st['log_probs_g']
        grp_seqs, ph_seq_lens = st['grp_seqs'], st['ph_seq_lens']
        spectral_lens, embeddings = st['spectral_lens'], st['embeddings']

        # Groups are a many-to-one relabelling of the phonemes, so they take the phoneme
        # segmentation directly: consistent with it by construction, and one DP instead of two.
        grp_list = grp_seqs.tolist()
        frame_groups = [[(int(grp_list[b][ti]), sf, ef, ti) for (_ph, sf, ef, ti) in fp]
                        for b, fp in enumerate(frame_phonemes)]

        timestamp_dicts = []
        for b in range(len(frame_phonemes)):
            self._account_targets(frame_phonemes[b], int(ph_seq_lens[b]), debug=debug)
            offset = (start_offset_times[b] if isinstance(start_offset_times, (list, tuple))
                      else start_offset_times)

            rows = {}
            for key, stamps, probs in (('phoneme_timestamps', frame_phonemes[b], log_probs_p[b]),
                                       ('group_timestamps', frame_groups[b], log_probs_g[b])):
                stamps = _calculate_confidences(probs, stamps)
                stamps = convert_to_ms(stamps, spectral_lens[b], offset, wav_lens[b],
                                       self.resampler_sample_rate,
                                       frame_stride_samples=self.frame_stride_wav)
                rows[key] = sorted(stamps, key=lambda x: x[5])
            # What scores the SIL / noise entries `post_process_segment` inserts later.
            rows['sil_tracks'] = [(float(offset) * 1000.0, torch.exp(
                log_probs_p[b][:int(spectral_lens[b]), self.silence_class]).numpy())]
            if st.get('vad_lp') is not None:
                rows['vad_track'] = (float(offset) * 1000.0,
                                     st['vad_lp'][b][:int(spectral_lens[b])].numpy())
            timestamp_dicts.append(rows)

        pooled_p, pooled_g = [None] * len(frame_phonemes), [None] * len(frame_phonemes)
        if extract_embeddings and embeddings is not None:
            for b in range(len(frame_phonemes)):
                n = int(spectral_lens[b])
                pooled_p[b] = weighted_pool_embeddings(
                    embeddings[b][:n], log_probs_p[b][:n],
                    timestamp_dicts[b]['phoneme_timestamps'])
                if do_groups:
                    pooled_g[b] = weighted_pool_embeddings(
                        embeddings[b][:n], log_probs_g[b][:n],
                        timestamp_dicts[b]['group_timestamps'])
        return timestamp_dicts, pooled_p, pooled_g

    # ======================================================================================
    # Long segments
    # ======================================================================================

    def detect_speech_segments(self, audio_wav, **kwargs):
        """
        Energy VAD over a waveform. Returns `[(start_sec, end_sec), ...]` for the speech spans.

        A utility for marking silent regions, trimming and sanity checks. The aligner itself
        does not use it.

        Args:
            audio_wav: waveform tensor, 1-D or (C, T).
            **kwargs: forwarded to `vad.detect_speech_segments`.
        """
        return _vad.detect_speech_segments(audio_wav, self.resampler_sample_rate, **kwargs)

    @torch.no_grad()
    def align_segment_whole(self, clip_wav, start_sec, end_sec, phoneme_sequence,
                            group_sequence=None, extract_embeddings=False, do_groups=False,
                            debug=False, word_num=None):
        '''
        Align one segment in a single decode on its own, UNPADDED audio.

        This is the path for every segment longer than `duration_max`. The
        batched path pads every segment to `duration_max` and would otherwise truncate a longer
        one silently, dropping its tail.
        '''
        wavs, wav_lens, ph_seqs, offsets, grp_seqs = self._whole_inputs(
            clip_wav, start_sec, end_sec, phoneme_sequence, group_sequence, do_groups)
        res, pe, ge = self.extract_timestamps_from_segment_batch(
            wavs, wav_lens, ph_seqs, start_offset_times=offsets, group_sequences=grp_seqs,
            extract_embeddings=extract_embeddings, do_groups=do_groups, debug=debug,
            word_nums=None if word_num is None else [word_num])
        return res[0], pe[0], ge[0]

    def _whole_inputs(self, clip_wav, start_sec, end_sec, phoneme_sequence, group_sequence,
                      do_groups):
        """`align_segment_whole`'s batch of one: (wavs, wav_lens, phoneme_sequences,
        start_offset_times, group_sequences) as `extract_timestamps_from_segment_batch` takes
        them."""
        sr = self.resampler_sample_rate
        wav = clip_wav.mean(dim=0) if clip_wav.dim() > 1 else clip_wav
        a = max(0, int(start_sec * sr))
        b = int(end_sec * sr) if (end_sec is not None and end_sec > 0) else wav.shape[0]
        wav = self._rms_normalize(wav[a:min(b, wav.shape[0])])
        grp = ([list(group_sequence)] if (do_groups and group_sequence is not None) else None)
        return wav.unsqueeze(0), [wav.shape[0]], [list(phoneme_sequence)], [start_sec], grp

    # ======================================================================================
    # Text, segments and output
    # ======================================================================================

    def _map_phonemes_to_groups(self, phoneme_sequence):
        """Map phoneme ids to their phoneme-group ids, in the loaded inventory."""
        group_sequence = []
        for ph_idx in phoneme_sequence:
            ph_idx_val = ph_idx.item() if isinstance(ph_idx, torch.Tensor) else int(ph_idx)
            group_sequence.append(self.phoneme_id_to_group_id.get(ph_idx_val, self.pad_group))
        return torch.tensor(group_sequence, dtype=torch.long)

    def _align_words(self, phoneme_ts, word_num, words_list):
        '''
        Group phoneme timestamps into words.

        Phonemes are matched to words by their `target_seq_idx`, NOT by their position in
        `phoneme_ts`. The two differ whenever the aligner declined a target - a SIL the
        phonemizer wrote for a comma the speaker did not pause at is the normal case - and
        pairing them positionally would shift every later word onto the wrong phonemes.

        Args:
            phoneme_ts: the segment's phoneme_ts dicts, in time order.
            word_num: word index per TARGET phoneme, from the phonemizer.
            words_list: the segment's words.
        '''
        if not phoneme_ts or not word_num:
            return []

        by_word = {}
        for ph in phoneme_ts:
            ti = int(ph.get("target_seq_idx", -1))
            if not (0 <= ti < len(word_num)):
                continue
            by_word.setdefault(int(word_num[ti]), []).append(ph)

        words_ts = []
        for word_idx in sorted(by_word):
            phones = sorted(by_word[word_idx], key=lambda p: p["start_ms"])
            words_ts.append({
                "word": (words_list[word_idx] if word_idx < len(words_list)
                         else f"UNK_WORD_{word_idx}"),
                "start_ms": phones[0]["start_ms"],
                "end_ms": phones[-1]["end_ms"],
                "confidence": sum(p.get("confidence") or 0.0 for p in phones) / len(phones),
                self.phonemes_key: [p["phoneme_id"] for p in phones],
                "ipa": [p["ipa_label"] for p in phones],
            })
        return words_ts

    def phonemize_sentence(self, text):
        """Phonemize a sentence.

        Args:
            text (str): The input text to phonemize.
        Returns:
            dict with keys:
                - text: original sentence
                - eipa: the G2P's phonemes in IPA (one-to-one with the mapped phonemes)
                - mipa: the inventory label each one was mapped to
                - `self.phonemes_key` ("local_ph" for std, "ph66" for ph66): phoneme ids
                - `self.phoneme_groups_key` ("gold_phg" / "pg16"): phoneme group ids
                - words: the words
                - word_num: word index per phoneme
            and, for the std set, `tone`, `stress` and `length` per phoneme and `ipa_source`
            per word (where its reading came from: 'pin', 'lexicon', 'model', ...).
        """
        return self.phonemizer.phonemize_sentence(text)

    def pin(self, word, ipa):
        """
        Fix the pronunciation of `word` in the aligner's language, from the next call on.

            aligner.pin("Islington", "ˈɪzlɪŋtən")

        std only. A word with capitals matches only as written; one without matches any case.
        Raises `g2p.PinError` if the IPA has a sound the language's G2P has no token for.
        """
        self._require_std("pin()").pin(word, ipa)

    def unpin(self, word):
        """Undo `pin(word, ...)`, or the pin of `word` given to the constructor."""
        self._require_std("unpin()").unpin(word)

    def _require_std(self, what):
        if self.phoneme_set != "std":
            raise ValueError(f"{what} works in the std phoneme set only; ph66 words are read "
                             f"by espeak-ng")
        return self.phonemizer

    def phonemize_ipa(self, ipa):
        """Phonemize a transcription already written in IPA, without the G2P or espeak-ng.

        Words are separated by spaces, `|` and `‖` mark pauses (see `phonemizers.ipa_input`).
        Returns the same dict as `phonemize_sentence`. std reads stress, length and tone into
        their layers (`StdPhonemizer.phonemize_ipa`); ph66 maps each phone as it maps
        espeak-ng's and drops stress and tone (`ph66.ph66_phonemize_ipa`). Warns about every
        phoneme that could not be aligned as written.
        """
        if self.phoneme_set == "ph66":
            from .phonemizers.ph66 import ph66_phonemize_ipa
            out = ph66_phonemize_ipa(self.phonemizer, ipa)
            if out["unmapped"]:
                self._warn(f"IPA phonemes ph66 has no label for, left out: "
                           f"{' '.join(out['unmapped'])}")
            return out
        out = self.phonemizer.phonemize_ipa(ipa)
        unmapped = out.get("gold_unmapped") or []
        if unmapped:
            self._warn(f"IPA phonemes outside the gold inventory, aligned as <unk>: "
                       f"{' '.join(unmapped)}")
        folded, written = set(), None
        for e, m in zip(out["eipa"], out["mipa"]):
            written = written if e == "-" else e      # "-": the phoneme before, continued
            if m == "<unk>" and written not in unmapped:
                folded.add(written)
        folded = sorted(folded)
        if folded:
            self._warn(f"IPA phonemes the {out['lang_group']} model has no token for, aligned "
                       f"as <unk>: {' '.join(folded)}. Another language group's model may "
                       f"cover them (see {_TOKENS_BY_GROUP_URL}).")
        return out

    def _choose_readings(self, seg, clip_wav, ts):
        """
        `ts` (a phonemized segment) with each of its open heteronyms read as the audio fits
        best: the segment is aligned once per reading, with the same posteriors and decoder
        settings as the alignment proper, and the best-scoring path's reading is kept. A tie
        (readings with the same tokens) goes to the reading listed first. One heteronym at a
        time, the ones before it already chosen. Any language: the readings are whatever the
        G2P lists.

        A segment longer than `duration_max`, or one decoded in windows, keeps its readings.
        """
        open_ = [h for h in ts.get("heteronyms") or () if h.get("tokens")]
        if not open_:
            return ts
        from .phonemizers import std as _std
        start, end = float(seg["start"]), float(seg["end"])
        if end - start > self.seg_duration_max:
            return ts
        wav, wav_len, error = self.chop_wav(clip_wav, int(start * self.resampler_sample_rate),
                                            int(end * self.resampler_sample_rate))
        if error:
            return ts
        key = self.phonemes_key
        with torch.no_grad():
            st = self._forward_batch(wav.unsqueeze(0), [wav_len], [ts[key]], None, False,
                                     word_nums=[ts["word_num"]])
        for n in range(len(ts["heteronyms"])):
            h = ts["heteronyms"][n]
            if not h.get("tokens"):
                continue
            candidates = [_std.with_reading(ts, h, k) for k in range(len(h["tokens"]))]
            scores = self._path_scores(st, [c[key] for c in candidates],
                                       [c["word_num"] for c in candidates])
            if any(sc is None for sc in scores):
                continue
            best = max(range(len(candidates)), key=lambda k: (scores[k], -k))
            ts = candidates[best]
            ts["heteronyms"] = [dict(x, by="audio") if i == n else x
                                for i, x in enumerate(ts["heteronyms"])]
        return ts

    def _path_scores(self, st, seqs, word_nums):
        """
        The decoder's best-path score for each of `seqs` on the ONE segment of `st` (a
        `_forward_batch` result), or None where it has none (decoded in windows, or the
        sequence does not fit). The rows are the same audio, so the class prior is the
        segment's own whatever the number of rows.
        """
        n = len(seqs)

        def rows(x):
            return None if x is None else x.expand(n, *x.shape[1:]).contiguous()
        lens = torch.tensor([len(s) for s in seqs], dtype=torch.long)
        width = int(lens.max())
        padded = torch.tensor([list(s) + [self.pad_class] * (width - len(s)) for s in seqs],
                              dtype=torch.long)
        sil_after = None
        if self.decoder_hp['word_sil']:
            sil_after = torch.zeros((n, width), dtype=torch.bool)
            for b, wn in enumerate(word_nums):
                flags = word_boundaries(wn)[:width]
                if flags:
                    sil_after[b, :len(flags)] = torch.tensor(flags, dtype=torch.bool)
        aligned = align_batch(rows(st['log_probs_p']), padded, lens, rows(st['spectral_lens']),
                              flux=rows(st['flux']), energy=rows(st['energy']),
                              sil_after=sil_after, clicks=rows(st['clicks']),
                              voicing=rows(st['voicing']), vad=rows(st['vad']),
                              **self._align_kwargs())
        return [a.get("score") if a else None for a in aligned]

    def _phonemize_segment(self, seg):
        """
        One input segment -> its phonemized dict.

        Normally that is the segment's text through the phonemizer. A segment that already
        carries `gold_ph` - a ZerZabar `.gs.json` segment - is used as it is in the std
        set, so a corpus phonemized once is not phonemized again (and the G2P model is never
        loaded for it). `gold_ph` is language-group independent, which is why it is the one
        pre-phonemized form accepted here; a caller holding ids in the model's own label
        space can hand them to `extract_timestamps_from_segment_batch` directly.

        A segment with an `ipa` string is phonemized from that IPA (`phonemize_ipa`), not
        from its text, and the G2P is not used for it either.
        """
        if self.phoneme_set == "std" and seg.get("gold_ph"):
            return self.phonemizer.phonemize_gold(seg)
        if seg.get("ipa"):
            return self.phonemize_ipa(seg["ipa"])
        return self.phonemize_sentence(seg["text"])

    def _prefetch_g2p(self, segs):
        """
        Run the new words of all `segs` through the G2P in large batches before they are
        phonemized one by one, which then only reads the G2P's word cache. Only the std set
        has a G2P model; segments carrying `gold_ph` never reach it.
        """
        prefetch = getattr(self.phonemizer, "prefetch", None)
        if prefetch is None:
            return
        prefetch([seg["text"] for seg in segs
                  if not (self.phoneme_set == "std" and seg.get("gold_ph"))
                  and not seg.get("ipa")])

    def post_process_segment(self, segment, ts, phoneme_sequence, phoneme_timestamps,
                             group_timestamps=None, debug=False, audio=None, sil_tracks=None,
                             vad_track=None):
        """
        Turn one segment's framestamps into the output dicts, with coverage and words.

        `audio`, the CLIP's waveform (the segment's start/end index it), lets the stretches no
        phone covers be labelled SIL / noise (`fill_nonspeech`); without it they stay gaps.
        `sil_tracks` are the SIL posteriors that score those entries (`nonspeech.span_confidence`);
        without them an inserted entry's confidence is 0.0.
        `vad_track`, `(start_ms, logprobs)` from huffvad, lets the VAD settings act after
        decoding (`huffvad.post`): `vad_trail_ms` and `vad_breath`; and `fill_nonspeech` then
        keeps a short gap the VAD calls non-speech instead of closing it.
        """
        coverage_analysis = self.analyze_alignment_coverage(
            phoneme_sequence, phoneme_timestamps, self.phoneme_id_to_label)

        if debug:
            print("Alignment Coverage Analysis:")
            print(f"  Target phonemes: {coverage_analysis['target_count']}")
            print(f"  Aligned phonemes: {coverage_analysis['aligned_count']}")
            print(f"  Coverage ratio: {coverage_analysis['coverage_ratio']:.2%}")
            if coverage_analysis['missing_phonemes']:
                print(f"  Missing: {coverage_analysis['missing_phonemes']}")
            if coverage_analysis['extra_phonemes']:
                print(f"  Extra: {coverage_analysis['extra_phonemes']}")

        ts_out_segment = segment.copy()
        ts_out_segment["coverage_analysis"] = coverage_analysis
        ts_out_segment["ipa"] = ts.get("eipa", "")
        ts_out_segment["word_num"] = ts.get("word_num", "")
        ts_out_segment["words"] = ts.get("words", "")
        if ts.get("ipa_source") is not None:            # std: one per word
            ts_out_segment["ipa_source"] = ts["ipa_source"]
        if ts.get("heteronyms"):
            ts_out_segment["heteronyms"] = [{k: v for k, v in h.items() if k != "tokens"}
                                            for h in ts["heteronyms"]]

        ts_out_segment["phoneme_ts"] = [
            {
                "phoneme_id": int(ph_idx),
                "phoneme_label": self.phoneme_id_to_label.get(ph_idx, f"UNK_{ph_idx}"),
                "ipa_label": (ts_out_segment["ipa"][target_seq_idx]
                              if 0 <= target_seq_idx < len(ts_out_segment["ipa"])
                              else "overflow"),
                "start_ms": float(start_ms),
                "end_ms": float(end_ms),
                "confidence": float(confidence),
                "target_seq_idx": int(target_seq_idx),
                "index": idx
            }
            for idx, (ph_idx, start_frame, end_frame, target_seq_idx, confidence,
                      start_ms, end_ms) in enumerate(phoneme_timestamps)
        ]
        # The std set's suprasegmental layers, one value per target phoneme. They come from
        # the G2P, not from the audio: what the dictionary says, placed on the aligned phone.
        for layer in ("tone", "stress", "length"):
            values = ts.get(layer)
            if values is None:
                continue
            ts_out_segment[layer] = values
            for item in ts_out_segment["phoneme_ts"]:
                ti = item["target_seq_idx"]
                item[layer] = int(values[ti]) if 0 <= ti < len(values) else 0

        if self.fill_nonspeech and audio is not None and ts_out_segment["phoneme_ts"]:
            ts_out_segment["phoneme_ts"] = self._fill_nonspeech(
                ts_out_segment["phoneme_ts"], segment, audio,
                [layer for layer in ("tone", "stress", "length") if ts.get(layer) is not None],
                sil_tracks=sil_tracks, vad_track=vad_track)

        if vad_track is not None and ts_out_segment["phoneme_ts"]:
            ts_out_segment["phoneme_ts"] = self._vad_post(
                ts_out_segment["phoneme_ts"], vad_track,
                [layer for layer in ("tone", "stress", "length") if ts.get(layer) is not None])

        if debug:
            print(f"\nSegment: '{segment['text']}'")
            n = len(ts_out_segment["phoneme_ts"])
            for tsi, item in enumerate(ts_out_segment["phoneme_ts"]):
                if tsi < 20 or tsi >= n - 20:
                    print(f"{tsi}  Phoneme ID: {item['phoneme_id']}, "
                          f"label: {item['phoneme_label']}, IPA: {item['ipa_label']}, "
                          f"Start: {int(item['start_ms'])} ms, End: {int(item['end_ms'])} ms, "
                          f"Confidence: {item.get('confidence') or 0.0:.3f}")
                elif tsi == 20:
                    print("... (omitting middle phonemes for brevity) ...")

        if group_timestamps is not None:
            ts_out_segment["group_ts"] = [
                {
                    "group_id": int(grp_idx),
                    "group_label": self.group_id_to_label.get(grp_idx, f"UNK_{grp_idx}"),
                    "start_ms": float(start_ms),
                    "end_ms": float(end_ms),
                    "confidence": float(confidence),
                    "target_seq_idx": int(target_seq_idx),
                    "index": idx
                }
                for idx, (grp_idx, start_frame, end_frame, target_seq_idx, confidence,
                          start_ms, end_ms) in enumerate(group_timestamps)
            ]

        ts_out_segment["words_ts"] = self._align_words(
            ts_out_segment["phoneme_ts"], ts.get("word_num", []), ts.get("words", []))
        return ts_out_segment

    def _vad_post(self, phoneme_ts, vad_track, layers):
        """The VAD's after-decoding steps on one segment's entries (`huffvad.post`)."""
        hp = self.decoder_hp
        if hp.get('vad_trail_ms'):
            phoneme_ts = _huffvad_post.extend_phone_ends(
                phoneme_ts, vad_track, max_ms=float(hp['vad_trail_ms']),
                threshold=float(hp['vad_trail_threshold']), ms_per_frame=self.ms_per_frame)
        if hp.get('vad_breath'):
            breath_id = self.phoneme_label_to_id.get("noise")
            if breath_id is None or breath_id == self.pad_class:
                breath_id = self.silence_class        # ph66: no usable noise slot
            phoneme_ts = _huffvad_post.label_breaths(
                phoneme_ts, vad_track, breath_id, prob=float(hp['vad_breath_prob']),
                min_ms=float(hp['vad_breath_min_ms']), ms_per_frame=self.ms_per_frame,
                layers=layers)
        return phoneme_ts

    def _fill_nonspeech(self, phoneme_ts, segment, audio, layers, sil_tracks=None,
                        vad_track=None):
        """`nonspeech.fill_nonspeech` over one segment of `audio` (the clip, any shape)."""
        sr = self.resampler_sample_rate
        a = max(0, int(round(float(segment["start"]) * sr)))
        b = min(audio.shape[-1], int(round(float(segment["end"]) * sr)))
        # Cut first: `audio` is the whole recording, and this runs once per segment.
        wav = audio[..., a:b].float()
        if wav.dim() == 2:
            wav = wav.mean(dim=0)
        energy = _nonspeech.energy_db_per_ms(wav.cpu().numpy(), sr)
        noise_id = self.phoneme_label_to_id.get("noise")
        if noise_id == self.pad_class:
            noise_id = None                     # ph66: its 'noise' slot is the batch filler
        # With the VAD run, a gap too short to count as a pause is still kept when the VAD
        # hears non-speech there, instead of being covered by the phone next to it.
        is_pause = (None if vad_track is None
                    else _huffvad_post.pause_test(vad_track, self.ms_per_frame))
        return _nonspeech.fill_nonspeech(
            phoneme_ts, a * 1000.0 / sr, b * 1000.0 / sr, energy, self.silence_class,
            noise_id, layers=layers, sil_tracks=sil_tracks, ms_per_frame=self.ms_per_frame,
            is_pause=is_pause)

    def _result_header(self):
        """
        An empty result: the segment list, plus what the ids in it mean. A `phoneme_id` is
        only meaningful next to its inventory - 5 is one phoneme in ph66 and another in every
        std language group - so every result says which one it was written in.
        """
        return {"phoneme_set": self.inventory.name, "lang": self.lang, "segments": []}

    @staticmethod
    def _set_audio_file(result, audio_file):
        """
        Record which audio file a result belongs to, as its base name only (no directories),
        so a saved `.vs.json` can be paired with its audio again, e.g. by the web interface.
        The key goes before `segments` so it reads as part of the header.
        """
        if not audio_file or not isinstance(result, dict):
            return result
        name = os.path.basename(str(audio_file))
        segments = result.pop("segments", [])
        result["audio_file"] = name
        result["segments"] = segments
        return result

    def process_segments(self, srt_data, audio_wavs, extract_embeddings=False, do_groups=False,
                         batch_size=16, debug=False):
        """
        Process multiple audio clips, each with multiple time-bounded segments.

        Args:
            srt_data: list of dicts (one per clip), each with a "segments" key holding
                `{"start", "end", "text"}` dicts. A single such dict is also accepted. In the
                std set a segment that also carries `gold_ph` (a ZerZabar `.gs.json`
                segment) is aligned from those phonemes and its text is not re-phonemized;
                in either set, one that carries `ipa` (an IPA string, see `phonemize_ipa`) is
                aligned from that IPA, and then needs no `text`.
            audio_wavs: list of waveform tensors, one per clip. A single (C, T) or batched
                (B, C, T) tensor is also accepted.
            extract_embeddings: also return confidence-pooled embeddings.
            do_groups: also emit phoneme group timestamps.
            batch_size: segments per forward pass. Lower it if memory is tight.
            debug: print per-segment detail.

        Returns:
            List of dicts (one per clip) with a "segments" key. With
            `extract_embeddings=True`, `(batch_results, phoneme_embeddings, group_embeddings)`.
        """
        if isinstance(audio_wavs, torch.Tensor):
            if audio_wavs.dim() == 3:
                audio_wavs = [audio_wavs[i] for i in range(audio_wavs.size(0))]
            elif audio_wavs.dim() == 2:
                audio_wavs = [audio_wavs]
            else:
                raise ValueError(f"Expected audio_wavs of 2D (C,T) or 3D (B,C,T), got "
                                 f"{audio_wavs.dim()}D")

        if isinstance(srt_data, dict):
            srt_data = [srt_data]
        if len(srt_data) != len(audio_wavs):
            raise ValueError(f"Batch size mismatch: {len(srt_data)} srt items vs "
                             f"{len(audio_wavs)} audio waveforms.")

        for bi, batch_item in enumerate(srt_data):
            if "segments" not in batch_item:
                raise ValueError(f"Batch item {bi} missing 'segments' key. "
                                 f"Keys: {list(batch_item.keys())}")
            for si, seg in enumerate(batch_item["segments"]):
                if seg.get("ipa") and "text" not in seg:
                    seg["text"] = seg["ipa"]
                if not all(k in seg for k in ("start", "end", "text")):
                    raise ValueError(f"Batch {bi}, segment {si} missing required keys "
                                     f"(start/end/text). Has: {list(seg.keys())}")

        num_batch = len(srt_data)

        # --- flatten sub-segments across all clips, tracking the clip they came from -------
        flat_items = []                       # (batch_idx, segment_dict, clip_audio_wav)
        for bi, (batch_item, clip_wav) in enumerate(zip(srt_data, audio_wavs)):
            for seg in batch_item["segments"]:
                flat_items.append((bi, seg, clip_wav))

        if not flat_items:
            empty = [self._result_header() for _ in range(num_batch)]
            if extract_embeddings:
                return empty, [[] for _ in range(num_batch)], [[] for _ in range(num_batch)]
            return empty

        self._prefetch_g2p([seg for _, seg, _ in flat_items])
        ts_outs = [self._phonemize_segment(seg) for _, seg, _ in flat_items]
        if self.choose_readings:
            ts_outs = [self._choose_readings(seg, clip_wav, ts)
                       for (_, seg, clip_wav), ts in zip(flat_items, ts_outs)]
        phoneme_sequences = [ts[self.phonemes_key] for ts in ts_outs]
        group_sequences = ([ts[self.phoneme_groups_key] for ts in ts_outs] if do_groups
                           else [None] * len(flat_items))

        for (_, seg, _), ph_seq, grp_seq in zip(flat_items, phoneme_sequences, group_sequences):
            seg[self.phonemes_key] = ph_seq
            seg[self.phoneme_groups_key] = grp_seq

        valid_indices = []
        for i, ((bi, seg, _), ph_seq) in enumerate(zip(flat_items, phoneme_sequences)):
            if not ph_seq or len(ph_seq) < self.ph_seq_min:
                self._warn(f"skipping clip {bi}, segment '{seg.get('text', '')[:30]}': "
                           f"insufficient phoneme sequence ({len(ph_seq) if ph_seq else 0})")
                continue
            valid_indices.append(i)

        batch_results = [self._result_header() for _ in range(num_batch)]
        batch_p_embds = [[] for _ in range(num_batch)]
        batch_g_embds = [[] for _ in range(num_batch)]

        if not valid_indices:
            if extract_embeddings:
                return batch_results, batch_p_embds, batch_g_embds
            return batch_results

        flat_items_f = [flat_items[i] for i in valid_indices]
        ph_seqs_f = [phoneme_sequences[i] for i in valid_indices]
        grp_seqs_f = [group_sequences[i] for i in valid_indices]
        ts_outs_f = [ts_outs[i] for i in valid_indices]

        wavs_and_lens = [
            self.chop_wav(clip_wav,
                          int(seg["start"] * self.resampler_sample_rate),
                          int(seg["end"] * self.resampler_sample_rate))
            for _, seg, clip_wav in flat_items_f
        ]
        wavs, wav_lens, error_codes = zip(*wavs_and_lens)

        valid_indices = [i for i, code in enumerate(error_codes) if code == 0]
        if len(valid_indices) < len(flat_items_f):
            for i, code in enumerate(error_codes):
                if code != 0:
                    bi, seg, _ = flat_items_f[i]
                    self._warn(f"skipping clip {bi}, segment {seg['start']}-{seg['end']}s "
                               f"due to a chopping error ({code})")
            flat_items_f = [flat_items_f[i] for i in valid_indices]
            ph_seqs_f = [ph_seqs_f[i] for i in valid_indices]
            grp_seqs_f = [grp_seqs_f[i] for i in valid_indices]
            ts_outs_f = [ts_outs_f[i] for i in valid_indices]
            wavs = [wavs[i] for i in valid_indices]
            wav_lens = [wav_lens[i] for i in valid_indices]

        if not wavs:
            raise ValueError("All segments have audio chopping errors. "
                             "Cannot proceed with timestamp extraction.")

        start_times = [seg["start"] for _, seg, _ in flat_items_f]
        word_nums_f = [ts.get("word_num") for ts in ts_outs_f]
        results = [None] * len(flat_items_f)
        pooled_emb_p_list = [None] * len(flat_items_f)
        pooled_emb_g_list = [None] * len(flat_items_f)

        # --- route each segment to the path its length calls for --------------------------
        whole_ids, short_ids = [], []
        for i, (_bi, seg, _cw) in enumerate(flat_items_f):
            seg_dur = float(seg["end"]) - float(seg["start"])
            if seg_dur > self.seg_duration_max:
                # Longer than the batch padding: decode on its own rather than be truncated.
                whole_ids.append(i)
            else:
                short_ids.append(i)

        def store(ids, r_slice, p_slice, g_slice):
            for k, j in enumerate(ids):
                results[j] = r_slice[k]
                pooled_emb_p_list[j] = p_slice[k]
                pooled_emb_g_list[j] = g_slice[k]

        def whole_failed(i, ex):
            bi, seg, _ = flat_items_f[i]
            self._warn(f"alignment failed for clip {bi}, segment "
                       f"{seg['start']:.2f}-{seg['end']:.2f}s: {ex}")
            store([i], [{'phoneme_timestamps': [], 'group_timestamps': []}], [None], [None])

        slices = [short_ids[k:k + max(1, batch_size)]
                  for k in range(0, len(short_ids), max(1, batch_size))]
        pool = self._get_viterbi_pool() if (whole_ids or len(slices) > 1) else None

        if pool is None:
            for i in whole_ids:
                bi, seg, clip_wav = flat_items_f[i]
                try:
                    res, pe, ge = self.align_segment_whole(
                        clip_wav, float(seg["start"]), float(seg["end"]), ph_seqs_f[i],
                        group_sequence=grp_seqs_f[i] if do_groups else None,
                        extract_embeddings=extract_embeddings, do_groups=do_groups,
                        debug=debug, word_num=word_nums_f[i])
                except ValueError as ex:
                    whole_failed(i, ex)
                    continue
                store([i], [res], [pe], [ge])

        else:
            # --- n_jobs > 1: this process runs the model, the pool runs the Viterbi ---------
            # A job is a whole batch: (ids, the forward pass's outputs, inputs for the
            # post-processing, the future). At most 2 * n_jobs are held, which bounds the
            # posteriors kept in memory while keeping every worker busy.
            pending = collections.deque()

            def broken(ex):
                self.close()
                return RuntimeError(
                    "A Viterbi worker process died (n_jobs > 1). Workers are started with "
                    "'spawn', which re-imports the calling script: its top-level code must "
                    "be under `if __name__ == \"__main__\":`. Running out of memory also "
                    "ends a worker; lower n_jobs or batch_size if so.")

            def submit(kind, ids, wavs_b, lens_b, ph_b, offsets_b, grp_b):
                try:
                    st = self._forward_batch(wavs_b, lens_b, ph_b, grp_b, extract_embeddings,
                                             word_nums=[word_nums_f[j] for j in ids])
                except ValueError as ex:   # handled in collect(), as the serial path does
                    pending.append((kind, ids, None, lens_b, offsets_b, ex))
                else:
                    try:
                        fut = self._submit_viterbi(pool, st)
                    except BrokenProcessPool as ex:
                        raise broken(ex) from ex
                    pending.append((kind, ids, st, lens_b, offsets_b, fut))
                while len(pending) > 2 * pool.n_jobs:
                    collect(pending.popleft())

            def collect(job):
                kind, ids, st, lens_b, offsets_b, fut = job
                failed = fut if isinstance(fut, ValueError) else None
                if failed is None:
                    try:
                        aligned = fut.result()
                    except BrokenProcessPool as ex:
                        raise broken(ex) from ex

                def finish():
                    if failed is not None:
                        raise failed
                    frames = self._framestamps_from_batch(aligned, st['ph_seq_lens'],
                                                          st['spectral_lens'])
                    return self._finish_batch(st, frames, lens_b, offsets_b,
                                              extract_embeddings, do_groups, debug)

                if kind == 'whole':
                    try:
                        store(ids, *finish())
                    except ValueError as ex:
                        whole_failed(ids[0], ex)
                else:
                    store(ids, *self._align_slice(
                        ids, wavs, wav_lens, ph_seqs_f, grp_seqs_f, start_times, flat_items_f,
                        extract_embeddings, do_groups, debug, first=finish,
                        word_nums_f=word_nums_f))

            with torch.no_grad():
                for i in whole_ids:
                    _bi, seg, clip_wav = flat_items_f[i]
                    submit('whole', [i], *self._whole_inputs(
                        clip_wav, float(seg["start"]), float(seg["end"]), ph_seqs_f[i],
                        grp_seqs_f[i] if do_groups else None, do_groups))
                for ids in slices:
                    submit('short', ids, torch.stack([wavs[j] for j in ids], dim=0),
                           [wav_lens[j] for j in ids], [ph_seqs_f[j] for j in ids],
                           [start_times[j] for j in ids],
                           [grp_seqs_f[j] for j in ids] if do_groups else None)

        if pool is not None:
            while pending:
                collect(pending.popleft())
        else:
            # --- serial: the rest go through the batched single-shot path -----------------
            for ids in slices:
                store(ids, *self._align_slice(
                    ids, wavs, wav_lens, ph_seqs_f, grp_seqs_f, start_times, flat_items_f,
                    extract_embeddings, do_groups, debug, word_nums_f=word_nums_f))

        for idx, ((bi, seg, _), result, ts) in enumerate(zip(flat_items_f, results, ts_outs_f)):
            processed = self.post_process_segment(
                seg, ts, seg[self.phonemes_key], result["phoneme_timestamps"],
                result["group_timestamps"] if do_groups else None, debug=debug,
                audio=flat_items_f[idx][2], sil_tracks=result.get("sil_tracks"),
                vad_track=result.get("vad_track"))
            batch_results[bi]["segments"].append(processed)

            if extract_embeddings:
                if pooled_emb_p_list[idx] is not None:
                    batch_p_embds[bi].append(pooled_emb_p_list[idx].detach().cpu())
                if do_groups and pooled_emb_g_list[idx] is not None:
                    batch_g_embds[bi].append(pooled_emb_g_list[idx].detach().cpu())

        self._report_confidence(batch_results, debug=debug)

        if debug:
            total_segments = sum(len(item["segments"]) for item in batch_results)
            print(f"\n{'=' * 60}\nPROCESSING SUMMARY\n{'=' * 60}")
            print(f"Clip items: {num_batch}, Segments processed: {total_segments}")
            print(f"Totals, Segments processed: {self.total_segments_processed}",
                  f"\tSegments bad: {self.total_segments_bad}",
                  f"\tPhonemes aligned: {self.total_phonemes_aligned}",
                  f"\tTarget phonemes: {self.total_phonemes_target}",
                  f"\tPhonemes missed: {self.total_phonemes_missed}")
            print(f"{'=' * 60}")

        if extract_embeddings:
            return batch_results, batch_p_embds, batch_g_embds
        return batch_results

    def _align_slice(self, ids, wavs, wav_lens, ph_seqs_f, grp_seqs_f, start_times,
                     flat_items_f, extract_embeddings, do_groups, debug, first=None,
                     word_nums_f=None):
        """
        One batched forward+decode over `ids`, falling back to one segment at a time if any
        of them cannot be aligned.

        The fallback matters because the decode raises for the WHOLE batch as soon as one
        segment's text outruns its audio; retrying individually costs one extra pass over a
        handful of segments and keeps the rest of the slice.

        `first`, when given, stands in for the batched attempt: a callable returning its result
        or raising its ValueError - the pool's Viterbi for this slice, already computed.
        """
        def run(subset):
            return self.extract_timestamps_from_segment_batch(
                torch.stack([wavs[j] for j in subset], dim=0),
                [wav_lens[j] for j in subset],
                [ph_seqs_f[j] for j in subset],
                start_offset_times=[start_times[j] for j in subset],
                group_sequences=[grp_seqs_f[j] for j in subset] if do_groups else None,
                extract_embeddings=extract_embeddings, do_groups=do_groups, debug=debug,
                word_nums=None if word_nums_f is None else [word_nums_f[j] for j in subset])

        try:
            return first() if first is not None else run(ids)
        except ValueError as ex:
            if len(ids) == 1:
                bi, seg, _ = flat_items_f[ids[0]]
                self._warn(f"could not align clip {bi}, segment '{seg['text'][:40]}' "
                           f"({wav_lens[ids[0]] / self.resampler_sample_rate:.2f}s, "
                           f"{len(ph_seqs_f[ids[0]])} phonemes): {ex}")
                return ([{'phoneme_timestamps': [], 'group_timestamps': []}], [None], [None])
            self._info(f"  a segment in this batch of {len(ids)} could not be aligned "
                       f"({ex}); retrying them one at a time")

        r_out, p_out, g_out = [], [], []
        for j in ids:
            r, p, g = self._align_slice([j], wavs, wav_lens, ph_seqs_f, grp_seqs_f,
                                        start_times, flat_items_f, extract_embeddings,
                                        do_groups, debug, word_nums_f=word_nums_f)
            r_out += r
            p_out += p
            g_out += g
        return r_out, p_out, g_out

    def _report_confidence(self, batch_results, debug=False):
        """
        Flag segments whose alignment does not look trustworthy.

        Two patterns, both written into `coverage_analysis["bad_alignment"]`:
          - too many low-confidence phonemes overall (`bad_confidence_threshold`);
          - a healthy head and a collapsed tail, which is the signature of an alignment that
            starts on the right audio and then runs away from it.
        """
        for bi, batch_item in enumerate(batch_results):
            for si, seg_out in enumerate(batch_item["segments"]):
                self.total_segments_processed += 1
                phoneme_ts = seg_out.get("phoneme_ts")
                if not phoneme_ts:
                    self.total_segments_failed += 1
                    continue

                # Only the text's phones: inserted SIL / noise entries are not targets.
                phoneme_ts = [t for t in phoneme_ts if int(t.get("target_seq_idx", -1)) >= 0]
                predicted_sequence = [t["phoneme_id"] for t in phoneme_ts]
                if predicted_sequence == seg_out.get(self.phonemes_key):
                    self.perfect_matches += 1

                if len(phoneme_ts) <= 60:
                    continue

                confidences = [t.get("confidence") or 0.0 for t in phoneme_ts]
                avg_confidence = sum(confidences) / len(confidences)
                low = sum(1 for c in confidences if c < self.low_confidence_level)
                low_ratio = low / len(confidences)

                # `si` counts SURVIVING segments, so it does not index the caller's input once
                # anything has been skipped. The time range does identify the segment, so both
                # warnings carry it.
                seg_where = (f"Clip {bi}, segment {si + 1} "
                             f"({float(seg_out.get('start', 0)):.2f}-"
                             f"{float(seg_out.get('end', 0)):.2f}s)")

                flagged = False
                if low_ratio > self.bad_confidence_threshold:
                    self._info(f"  WARNING: {seg_where} has too many phonemes below "
                               f"confidence {self.low_confidence_level:g}: {low_ratio:.2%} "
                               f"({low}/{len(confidences)}) avg={avg_confidence:.3f}")
                    flagged = True

                head = sum(confidences[10:30]) / 20
                tail = sum(confidences[-30:-10]) / 20
                if head > 0.1 and tail < 0.1:
                    seg_dur = float(seg_out.get("end", 0)) - float(seg_out.get("start", 0))
                    n_ph = len(seg_out.get(self.phonemes_key) or phoneme_ts)
                    pps = (n_ph / seg_dur) if seg_dur > 0 else 0.0
                    dense = (f" Note {n_ph} phonemes in {seg_dur:.1f}s is {pps:.1f}/s, above "
                             f"the {DENSE_PHONEMES_PER_SECOND:g}/s this aligner assumes "
                             f"speech runs at; if the audio is not unusually fast, check the "
                             f"transcript for text that is not spoken in this segment."
                             if pps > DENSE_PHONEMES_PER_SECOND else "")
                    self._warn(f"Bad confidence pattern in {seg_where}: first 20 avg "
                               f"{head:.3f} vs last 20 avg {tail:.3f}. The alignment starts on "
                               f"the right audio and then loses it.{dense}")
                    flagged = True

                if flagged:
                    seg_out["coverage_analysis"]["bad_alignment"] = True
                    self.total_segments_bad += 1

    def process_srt_file(self, srt_path, audio_path, ts_out_path=None, extract_embeddings=False,
                         vspt_path=None, do_groups=False, batch_size=16, debug=False, ipa=False):
        """
        Align every segment of an SRT-style JSON transcript against an audio file.

        Args:
            srt_path: input JSON, e.g. `{"segments": [{"start": 0.0, "end": 9.2, "text": ""}]}`
            audio_path: audio file to align against
            ts_out_path: where to write the output JSON
            extract_embeddings: also pool per-phoneme embeddings
            vspt_path: where to save those embeddings (.pt)
            do_groups: also emit group timestamps
            batch_size: segments per forward pass
            debug: print detailed progress
            ipa: every segment's text is IPA (see `phonemize_ipa`). A segment that has its own
                `ipa` key is read from that either way.
        """
        try:
            if not os.path.exists(srt_path):
                self._warn(f"SRT file does not exist: {srt_path}")
                return None
            with open(srt_path, "r", encoding="utf-8-sig") as file:
                srt_data = json.load(file)
            if "segments" not in srt_data:
                raise ValueError("SRT data does not contain 'segments' key")
            if len(srt_data["segments"]) == 0:
                self._warn(f"SRT file is empty or has no segments: {srt_path}")
                return None
            if ipa:
                for seg in srt_data["segments"]:
                    if not seg.get("ipa") and seg.get("text"):
                        seg["ipa"] = seg["text"]
            first = srt_data["segments"][0]
            if first.get("ipa") and "text" not in first:
                first["text"] = first["ipa"]
            if not all(k in first for k in ("text", "start", "end")):
                self._warn(f"SRT segments do not contain the required keys: {srt_path}")
                return None
            self._info(f"Loaded SRT file with {len(srt_data['segments'])} segments "
                       f"from {srt_path}")
        except Exception as e:
            traceback.print_exc()
            raise ValueError(f"Error reading SRT file {srt_path}: {e}") from e

        audio_wav = self.load_audio(audio_path)
        result = self.process_segments([{"segments": srt_data["segments"]}], [audio_wav],
                                       extract_embeddings=extract_embeddings,
                                       do_groups=do_groups, batch_size=batch_size, debug=debug)

        if extract_embeddings:
            batch_results, batch_p_embds, batch_g_embds = result
            vs_out_data = batch_results[0]
        else:
            vs_out_data = result[0]
        self._set_audio_file(vs_out_data, audio_path)

        if ts_out_path is not None:
            if os.path.dirname(ts_out_path):
                os.makedirs(os.path.dirname(ts_out_path), exist_ok=True)
            with open(ts_out_path, 'w', encoding='utf-8') as f:
                json.dump(vs_out_data, f, indent=4 if debug else None, ensure_ascii=False)
            if extract_embeddings and vspt_path is not None and batch_p_embds:
                torch.save((batch_p_embds[0], batch_g_embds[0]), vspt_path)
                self._info(f"Embeddings saved to: {vspt_path}")
            self._info(f"Results saved to: {ts_out_path}")

        return vs_out_data

    @staticmethod
    def textgrid_segments(textgrid_path, tier=None, ipa=False):
        """
        The non-empty intervals of one TextGrid tier as segments for `process_segments`.

        Args:
            textgrid_path: a Praat TextGrid (text format, long or short).
            tier: the tier's name, or its 1-based number. Default: the first interval tier
                with any text.
            ipa: the labels are IPA (each segment gets `ipa`), not orthographic text.

        Returns:
            `(segments, tier)`: `{"start", "end", "text"}` dicts (plus `ipa`), and the tier
            dict `read_textgrid` gave.
        """
        all_tiers = read_textgrid(textgrid_path)
        tiers = [t for t in all_tiers if t["class"] == "IntervalTier"]
        if not tiers:
            raise ValueError(f"{textgrid_path}: no interval tier")
        if tier is None:
            chosen = next((t for t in tiers if any(lab.strip() for _, _, lab in t["intervals"])),
                          tiers[0])
        elif isinstance(tier, int) or str(tier).isdigit():
            n = int(tier)
            if not 1 <= n <= len(all_tiers) or all_tiers[n - 1]["class"] != "IntervalTier":
                raise ValueError(f"{textgrid_path}: tier {n} is not an interval tier")
            chosen = all_tiers[n - 1]
        else:
            matches = [t for t in tiers if t["name"] == tier]
            if not matches:
                names = ", ".join(repr(t["name"]) for t in tiers)
                raise ValueError(f"{textgrid_path}: no interval tier named {tier!r} "
                                 f"(interval tiers: {names})")
            chosen = matches[0]
        segments = []
        for start, end, label in chosen["intervals"]:
            label = label.strip()
            if not label:
                continue
            seg = {"start": start, "end": end, "text": label}
            if ipa:
                seg["ipa"] = label
            segments.append(seg)
        return segments, chosen

    def process_textgrid_file(self, textgrid_path, audio_path, tier=None, ipa=False,
                              ts_out_path=None, textgrid_out_path=None,
                              extract_embeddings=False, vspt_path=None, do_groups=False,
                              batch_size=16, debug=False):
        """
        Align every labelled interval of a TextGrid tier against an audio file.

        Each non-empty interval is one segment (a sentence or so); empty ones are skipped.
        With `ipa=True` the labels are taken as IPA and aligned as written, so no G2P (or
        espeak-ng) is used and, in the std set, the language only picks the model: for a
        language BFA has no model for, set the closest one it has.

        Args:
            textgrid_path: input TextGrid.
            audio_path: audio file to align against.
            tier: tier name or 1-based number. Default: the first interval tier with text.
            ipa: the labels are IPA, not orthographic text.
            ts_out_path: where to write the output JSON.
            textgrid_out_path: where to write a TextGrid: phonemes and words, then the
                input tier, unchanged.
            extract_embeddings, vspt_path, do_groups, batch_size, debug: as in
                `process_srt_file`.
        """
        segments, chosen = self.textgrid_segments(textgrid_path, tier=tier, ipa=ipa)
        if not segments:
            self._warn(f"tier {chosen['name']!r} of {textgrid_path} has no labelled interval")
            return None
        self._info(f"Loaded {len(segments)} segments from tier {chosen['name']!r} "
                   f"of {textgrid_path}")

        audio_wav = self.load_audio(audio_path)
        result = self.process_segments([{"segments": segments}], [audio_wav],
                                       extract_embeddings=extract_embeddings,
                                       do_groups=do_groups, batch_size=batch_size, debug=debug)
        if extract_embeddings:
            batch_results, batch_p_embds, batch_g_embds = result
            vs_out_data = batch_results[0]
        else:
            vs_out_data = result[0]
        self._set_audio_file(vs_out_data, audio_path)

        if ts_out_path is not None:
            if os.path.dirname(ts_out_path):
                os.makedirs(os.path.dirname(ts_out_path), exist_ok=True)
            with open(ts_out_path, 'w', encoding='utf-8') as f:
                json.dump(vs_out_data, f, indent=4 if debug else None, ensure_ascii=False)
            if extract_embeddings and vspt_path is not None and batch_p_embds:
                torch.save((batch_p_embds[0], batch_g_embds[0]), vspt_path)
                self._info(f"Embeddings saved to: {vspt_path}")
            self._info(f"Results saved to: {ts_out_path}")
        if textgrid_out_path is not None:
            if os.path.dirname(textgrid_out_path):
                os.makedirs(os.path.dirname(textgrid_out_path), exist_ok=True)
            self.convert_to_textgrid(vs_out_data, output_file=textgrid_out_path,
                                     xmax=audio_wav.shape[-1] / self.sample_rate,
                                     extra_tiers=[(chosen["name"], chosen["intervals"])])
            self._info(f"TextGrid saved to: {textgrid_out_path}")
        return vs_out_data

    def process_sentence(self, text, audio_wav, extract_embeddings=False, do_groups=False,
                         debug=False, audio_file=None, ipa=False):
        """
        Align one sentence against one waveform.

        Args:
            text: the sentence.
            audio_wav: waveform tensor at the aligner's sample rate.
            extract_embeddings: also pool per-phoneme embeddings.
            do_groups: also emit group timestamps.
            debug: print detailed progress.
            audio_file: name of the audio file, stored in the output as `audio_file` (base
                name only). Optional.
            ipa: `text` is IPA (see `phonemize_ipa`), aligned as written without the G2P.

        Returns:
            The output dict, or `(output_dict, phoneme_embeddings, group_embeddings)` when
            `extract_embeddings` is set.
        """
        duration = audio_wav.shape[1] / self.sample_rate
        seg = {"start": 0.0, "end": duration, "text": text.strip()}
        if ipa:
            seg["ipa"] = seg["text"]
        srt_data = [{"segments": [seg]}]
        result = self.process_segments(srt_data, [audio_wav],
                                       extract_embeddings=extract_embeddings,
                                       do_groups=do_groups, debug=debug)
        if extract_embeddings:
            timestamps_output_dict, batch_p_embds, batch_g_embds = result
            self._set_audio_file(timestamps_output_dict[0], audio_file)
            return timestamps_output_dict[0], batch_p_embds[0], batch_g_embds[0]
        return self._set_audio_file(result[0], audio_file)

    def process_sentences_batch(self, texts, audio_wavs, extract_embeddings=False,
                                do_groups=False, debug=False):
        """
        Align a batch of sentences against their waveforms.

        Returns a list of output dicts, or `(list, phoneme_embeddings, group_embeddings)` when
        `extract_embeddings` is set.
        """
        assert len(texts) == len(audio_wavs), \
            f"Number of texts ({len(texts)}) must match number of waveforms ({len(audio_wavs)})"
        srt_data = []
        for text, audio_wav in zip(texts, audio_wavs):
            duration = audio_wav.shape[1] / self.sample_rate
            srt_data.append({"segments": [{"start": 0.0, "end": duration,
                                           "text": text.strip()}]})
        return self.process_segments(srt_data, audio_wavs,
                                     extract_embeddings=extract_embeddings,
                                     do_groups=do_groups, debug=debug)

    # ======================================================================================
    # Export helpers
    # ======================================================================================

    def convert_to_textgrid(self, timestamps_dict, output_file=None, include_confidence=False,
                            xmax=None, extra_tiers=None):
        """
        Convert an output dict to Praat TextGrid format, every segment in it.

        `xmax` is the file's duration in seconds (default: the last end time), and
        `extra_tiers`, `(name, [(start_s, end_s, label), ...])` pairs, are appended as they are.
        """
        textgrid_content = dict_to_textgrid(timestamps_dict, output_file=None,
                                            include_confidence=include_confidence,
                                            xmax=xmax, extra_tiers=extra_tiers)
        if output_file and textgrid_content is not None:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(textgrid_content)
        return textgrid_content

    def plot_mel_alignment(self, timestamps_dict, audio_wav, save_path,
                           segment_idx=0, vocoder_config=None):
        """
        Generate and save a mel spectrogram with phoneme boundary markers.

        Args:
            timestamps_dict (dict): output from `process_sentence` / `process_srt_file`.
            audio_wav (Tensor): waveform of shape (1, T) at `resampler_sample_rate`.
            save_path (str): destination. `.pt` saves the raw mel tensor instead of a plot.
            segment_idx (int): which segment to plot.
            vocoder_config (dict | None): forwarded to `extract_mel_spectrum`.

        Returns:
            str: the path the file was saved to.
        """
        if vocoder_config is None:
            vocoder_config = {
                'num_mels': 80, 'num_freq': 1025, 'n_fft': 1024,
                'hop_size': 256, 'win_size': 1024, 'sampling_rate': 22050,
                'fmin': 0, 'fmax': 8000,
                'model': 'nvidia/bigvgan_v2_22khz_80band_fmax8k_256x'
            }

        segments = timestamps_dict.get('segments', [])
        if not segments:
            raise ValueError("timestamps_dict has no segments")

        segment = segments[min(segment_idx, len(segments) - 1)]
        seg_start = segment.get('start', 0.0)
        seg_end = segment.get('end', audio_wav.shape[1] / self.resampler_sample_rate)
        phoneme_ts = segment.get('phoneme_ts', [])

        s = int(seg_start * self.resampler_sample_rate)
        e = int(seg_end * self.resampler_sample_rate)
        mel = self.extract_mel_spectrum(audio_wav[:, s:e], self.resampler_sample_rate,
                                        vocoder_config)

        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        if save_path.lower().endswith('.pt'):
            torch.save(mel, save_path)
            return save_path

        text_snippet = segment.get('text', '')
        _plot_mel_alignment(mel=mel, phoneme_ts=phoneme_ts, save_path=save_path,
                            segment_start_ms=seg_start * 1000.0,
                            title=f'"{text_snippet}"' if text_snippet else None)
        return save_path

    def analyze_alignment_coverage(self, target_sequence, aligned_timestamps, index_to_label):
        """
        Analyse how well the alignment covers the target sequence.

        Args:
            target_sequence: the target phoneme sequence
            aligned_timestamps: the aligned framestamps
            index_to_label: mapping from indices to phoneme labels

        Returns:
            dict: coverage counts, ratios and the labels that went missing.
        """
        target_set = set(target_sequence.tolist() if hasattr(target_sequence, 'tolist')
                         else target_sequence)
        aligned_set = set([ts[0] for ts in aligned_timestamps])

        missing = target_set - aligned_set
        extra = aligned_set - target_set
        coverage = len(target_set - missing) / len(target_set) if target_set else 1.0

        return {
            'target_count': len(target_set),
            'aligned_count': len(aligned_set),
            'missing_count': len(missing),
            'extra_count': len(extra),
            'coverage_ratio': coverage,
            'missing_phonemes': [index_to_label.get(p, f'UNK_{p}') for p in missing],
            'extra_phonemes': [index_to_label.get(p, f'UNK_{p}') for p in extra],
            'bad_alignment': coverage < 0.8,
        }

    def extract_mel_spectrum(self, wav, wav_sample_rate,
                             vocoder_config={'num_mels': 80, 'num_freq': 1025, 'n_fft': 1024,
                                             'hop_size': 256, 'win_size': 1024,
                                             'sampling_rate': 22050, 'fmin': 0, 'fmax': 8000,
                                             'model': 'nvidia/bigvgan_v2_22khz_80band_fmax8k_256x'}):
        '''
        Mel spectrogram compatible with the HiFiGAN/BigVGAN vocoders, so it can be inverted
        back to audio. See https://github.com/NVIDIA/BigVGAN

        Args:
            wav: input waveform of shape (1, T)
            wav_sample_rate: its sample rate
            vocoder_config: the vocoder's mel configuration

        Returns:
            mel: [T, num_mels]
        '''
        from .helpers.mel_spec import mel_spectrogram

        assert (wav.dim() == 2) and (wav.shape[0] == 1), \
            f"Expected input shape (1, T), got {tuple(wav.shape)}"

        if wav_sample_rate != vocoder_config['sampling_rate']:
            self._info(f"extract_mel_spectrum: resampling {wav_sample_rate} -> "
                       f"{vocoder_config['sampling_rate']} for vocoder compatibility")
            import librosa
            wav = torch.from_numpy(librosa.resample(
                wav.numpy(), orig_sr=wav_sample_rate,
                target_sr=vocoder_config['sampling_rate']))

        mel = mel_spectrogram(wav, n_fft=vocoder_config['n_fft'],
                              num_mels=vocoder_config['num_mels'],
                              sampling_rate=vocoder_config['sampling_rate'],
                              hop_size=vocoder_config['hop_size'],
                              win_size=vocoder_config['win_size'],
                              fmin=vocoder_config['fmin'], fmax=vocoder_config['fmax'])

        if mel.dim() == 3 and mel.shape[0] == 1 and mel.shape[1] == vocoder_config['num_mels']:
            mel = mel.squeeze(0)
        else:
            raise ValueError(f"Unexpected mel shape: {mel.shape}, expected "
                             f"[1, mel_dim, mel_len]")
        return mel.transpose(0, 1)          # (T, mel_dim)

    def ceil(self, float_value):
        return int(float_value) + (float_value % 1 > 0)

    def compress_frames(self, frames_list):
        '''
        Run-length encode a frame-wise label list:
        `[0,0,0,0,1,1,1,1,3]` -> `[(0,4),(1,4),(3,1)]`, each tuple `(value, count)`.
        '''
        if not frames_list:
            return []
        compressed = []
        current_value = frames_list[0]
        current_count = 1
        for value in frames_list[1:]:
            if value == current_value:
                current_count += 1
            else:
                compressed.append((current_value, current_count))
                current_value, current_count = value, 1
        compressed.append((current_value, current_count))
        return compressed

    def decompress_frames(self, compressed_frames):
        """Inverse of `compress_frames`."""
        decompressed = []
        for phn_id, count in compressed_frames:
            decompressed.extend([phn_id] * count)
        return decompressed

    def framewise_assortment(self, aligned_ts, total_frames, frames_per_second,
                             gap_contraction=5, select_key="phoneme_id", offset_ms=0):
        """
        Spread timestamped labels over a frame grid of the caller's choosing - e.g. a mel
        spectrogram's hop grid, which is not the model's 5 ms grid.

        Args:
            aligned_ts: a segment's `phoneme_ts`, `group_ts` or `words_ts` list.
            total_frames: frames in the target grid.
            frames_per_second: that grid's frame rate.
            gap_contraction: how many frames of an unlabelled gap to fill from each side.
            select_key: which field to write into each frame, e.g. "phoneme_id", "ipa_label",
                "group_id".
            offset_ms: subtracted from every timestamp. Pass the segment's own start when the
                grid begins at the segment rather than at the clip.
        """
        gap_fill_frame_value = -1       # sentinel: must not collide with any valid id (SIL=0)
        ms_per_frame = 1000.0 / frames_per_second

        aligned_ts.sort(key=lambda x: x["start_ms"])
        framewise_label = [gap_fill_frame_value] * total_frames

        # Stage 1: fill frames from the exact timestamp boundaries.
        for ts_item in aligned_ts:
            start_index = max(int((ts_item["start_ms"] - offset_ms) / ms_per_frame), 0)
            end_index = min(self.ceil((ts_item["end_ms"] - offset_ms) / ms_per_frame),
                            total_frames)

            if end_index - start_index > total_frames:
                self._info(f"Warning: timestamp start frame {start_index} exceeds total "
                           f"frames {total_frames}, skipping.")
                continue
            elif end_index > total_frames:
                self._info(f"Warning: timestamp end frame {end_index} exceeds total frames "
                           f"{total_frames}, clamping.")
                end_index = total_frames

            if select_key not in ts_item:
                raise ValueError(f"select_key '{select_key}' not found in timestamp item",
                                 ts_item)
            for frame_i in range(max(start_index - 1, 0), min(end_index + 1, total_frames)):
                if framewise_label[frame_i] == gap_fill_frame_value:
                    framewise_label[frame_i] = ts_item[select_key]

        # Stage 2: contract the gaps that are left.
        gaps = []
        i = 0
        while i < total_frames:
            if framewise_label[i] == gap_fill_frame_value:
                gap_start = i
                while i < total_frames and framewise_label[i] == gap_fill_frame_value:
                    i += 1
                gaps.append((gap_start, i))
            else:
                i += 1

        for gap_start, gap_end in gaps:
            if not (gap_start > 0 and gap_end <= total_frames):
                continue
            left_value = framewise_label[gap_start - 1]
            right_value = (framewise_label[gap_end] if gap_end < total_frames
                           else gap_fill_frame_value)
            if left_value == gap_fill_frame_value or not (
                    right_value != gap_fill_frame_value or gap_end == total_frames):
                continue

            gap_size = gap_end - gap_start
            if gap_size <= gap_contraction:
                # Small gap: fill it entirely from the left.
                for j in range(gap_start, gap_end):
                    framewise_label[j] = left_value
            elif gap_size <= gap_contraction * 2:
                # Medium gap: meet in the middle.
                midpoint = gap_start + gap_size // 2
                for j in range(gap_start, gap_end):
                    framewise_label[j] = left_value if j < midpoint else right_value
            else:
                # Large gap: contract `gap_contraction` frames from each side and leave the
                # rest unlabelled.
                for j in range(gap_start, min(gap_start + gap_contraction, gap_end)):
                    framewise_label[j] = left_value
                for j in range(gap_end - 1, max(gap_end - gap_contraction - 1, gap_start - 1),
                               -1):
                    framewise_label[j] = right_value

        return framewise_label
