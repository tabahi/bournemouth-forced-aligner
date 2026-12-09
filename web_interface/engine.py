"""
The compute side of the web interface: models, and the jobs the browser asks for.

The server keeps no user data. Every job gets the audio bytes and parameters from the browser,
and returns everything the browser needs (alignment, spectrogram, posteriors). Jobs run one at
a time on a single worker thread, because the models are large and not meant to be shared
between threads, and a local tool has one user.
"""

import base64
import io
import queue
import threading
import time
import traceback
import uuid

import numpy as np

SAMPLE_RATE = 16000

# Spectrogram on the model's own frame grid: hop 80 samples = 5 ms, so spectrogram column t
# lines up with posterior frame t of a segment that starts at a multiple of 5 ms.
MEL_N_FFT = 512
MEL_WIN = 400           # 25 ms
MEL_HOP = 80            # 5 ms
MEL_BINS = 80
MEL_FMAX = 8000
MEL_DB_RANGE = 80.0

WHISPER_MODELS = [
    ("openai/whisper-tiny", "tiny (~150 MB, fastest)"),
    ("openai/whisper-base", "base (~290 MB)"),
    ("openai/whisper-small", "small (~970 MB)"),
    ("openai/whisper-medium", "medium (~3 GB)"),
    ("openai/whisper-large-v3-turbo", "large-v3-turbo (~1.6 GB, best)"),
]
DEFAULT_WHISPER = "openai/whisper-base"


# ------------------------------------------------------------------------------------------
# Encoding helpers
# ------------------------------------------------------------------------------------------

def _b64(arr):
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")


def encode_probs(probs):
    """
    [T, C] probabilities -> uint8, sqrt-scaled: q = round(255 * sqrt(p)), p = (q / 255)^2.
    The sqrt keeps the low end precise (0.01 is stored to within ~0.001), which matters
    because std-model confidences of well-placed phones are often well below 0.1.
    """
    p = np.clip(np.asarray(probs, dtype=np.float32), 0.0, 1.0)
    q = np.rint(np.sqrt(p) * 255.0).astype(np.uint8)
    return {"shape": list(q.shape), "dtype": "uint8-sqrt", "data": _b64(q)}


def read_audio_bytes(data):
    """Audio file bytes -> mono float32 tensor [1, samples] at 16 kHz."""
    import soundfile as sf
    import torch
    try:
        x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except Exception as ex:
        raise ValueError(f"Could not read the audio file ({ex}). WAV, FLAC, OGG and MP3 "
                         f"are supported.") from ex
    x = x.mean(axis=1)
    if x.size == 0:
        raise ValueError("The audio file is empty.")
    if sr != SAMPLE_RATE:
        import librosa
        x = librosa.resample(x, orig_sr=sr, target_sr=SAMPLE_RATE)
    return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).unsqueeze(0)


def mel_spectrogram(wav):
    """[1, samples] at 16 kHz -> uint8 [T, MEL_BINS] in dB, top MEL_DB_RANGE dB kept."""
    import torch
    import torchaudio
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=SAMPLE_RATE, n_fft=MEL_N_FFT, win_length=MEL_WIN, hop_length=MEL_HOP,
        n_mels=MEL_BINS, f_min=0.0, f_max=MEL_FMAX, power=2.0, center=True)(wav[0])
    db = 10.0 * torch.log10(mel.clamp_min(1e-10))
    top = float(db.max())
    db = db.clamp(min=top - MEL_DB_RANGE)
    q = ((db - (top - MEL_DB_RANGE)) * (255.0 / MEL_DB_RANGE)).round().to(torch.uint8)
    q = q.T.contiguous().numpy()          # [T, bins], bin 0 = lowest frequency
    return {"shape": list(q.shape), "dtype": "uint8", "data": _b64(q),
            "hop_ms": 1000.0 * MEL_HOP / SAMPLE_RATE, "fmax": MEL_FMAX,
            "db_range": MEL_DB_RANGE}


# ------------------------------------------------------------------------------------------
# Models
# ------------------------------------------------------------------------------------------

class Models:
    """Loaded models, kept between jobs. One aligner per language group, one Whisper."""

    def __init__(self, device="auto", max_aligners=2):
        self.device = device
        self.max_aligners = max_aligners
        self._aligners = {}               # model_name -> BFA, oldest first
        self._whisper = None              # (model_id, pipeline)

    @staticmethod
    def resolve(lang):
        """BCP 47 code -> (model_name, canonical_lang, lang_group). Raises if unsupported."""
        from bournemouth_aligner import presets
        model_name, code, group, _note = presets.get_std_preset(lang)
        return model_name, code, group

    def aligner(self, lang, report):
        from bournemouth_aligner import BFA
        model_name, code, _group = self.resolve(lang)
        bfa = self._aligners.pop(model_name, None)
        if bfa is None:
            report(f"Loading aligner {model_name} (the first run downloads the model and "
                   f"the ~1.2 GB G2P model)")
            while len(self._aligners) >= self.max_aligners:
                old = self._aligners.pop(next(iter(self._aligners)))
                old.close()
            bfa = BFA(preset=code, lang=code, phoneme_set="std", device=self.device,
                      warn_level=1)
        elif bfa.lang != code:
            bfa._set_phonemizer("std", code)
        self._aligners[model_name] = bfa      # most recently used last
        return bfa

    def whisper(self, model_id, report):
        if self._whisper is not None and self._whisper[0] == model_id:
            return self._whisper[1]
        report(f"Loading Whisper {model_id} (downloaded on first use)")
        self._whisper = None
        from transformers import pipeline
        from bournemouth_aligner.utils import detect_device_automatically
        device = detect_device_automatically() if self.device == "auto" else self.device
        pipe = pipeline("automatic-speech-recognition", model=model_id, device=device)
        self._whisper = (model_id, pipe)
        return pipe


# ------------------------------------------------------------------------------------------
# Jobs
# ------------------------------------------------------------------------------------------

def _clean_segments(segments, duration):
    out = []
    for i, s in enumerate(segments or []):
        text = str(s.get("text", "")).strip()
        start = max(0.0, float(s.get("start", 0.0)))
        end = min(duration, float(s.get("end", duration)))
        if not text:
            continue
        if end - start < 0.05:
            raise ValueError(f"Segment {i + 1} is shorter than 50 ms ({start:.2f}-{end:.2f} s).")
        out.append({"start": start, "end": end, "text": text})
    if not out:
        raise ValueError("There is no text to align.")
    return out


def vad_probs(wav, start_sec, end_sec, n_frames):
    """
    The VAD's (`bournemouth_aligner.huffvad`) probabilities of speech / silence / breath /
    other noise over one segment, [n_frames, 4] on the segment's frame grid, as the aligner
    computes them for its own decisions.
    """
    from bournemouth_aligner import huffvad
    a = max(0, int(round(start_sec * SAMPLE_RATE)))
    b = min(wav.shape[1], int(round(end_sec * SAMPLE_RATE)))
    p = huffvad.frame_logprobs(wav[0, a:b], device="cpu").exp().numpy()
    out = np.zeros((n_frames, len(huffvad.CLASSES)), dtype=np.float32)
    out[:, huffvad.SILENCE] = 1.0              # past the VAD's last frame: silence
    n = min(n_frames, p.shape[0])
    out[:n] = p[:n]
    return out


def analysis(bfa, wav, segments, report):
    """Spectrogram of the whole clip + posteriors (model and VAD) for every segment."""
    report("Computing spectrogram and model posteriors")
    segs = []
    for s in segments:
        p = bfa.frame_posteriors(wav, s["start"], s["end"])
        n = int(p["phoneme"].shape[0])
        segs.append({
            "start_sec": p["start_sec"],
            "ms_per_frame": p["ms_per_frame"],
            "phoneme": encode_probs(p["phoneme"].numpy()),
            "tone": encode_probs(p["tone"].numpy()) if p["tone"] is not None else None,
            "vad": encode_probs(vad_probs(wav, p["start_sec"], s["end"], n)),
        })
    return {"mel": mel_spectrogram(wav), "segments": segs}


def apply_vad_settings(bfa, params, breath=True):
    """
    The page's VAD switches onto the (shared, cached) aligner, every job, so one job's choice
    does not leak into the next (`BFA.set_vad`). `vad_breath` is only offered where whole
    segments are aligned.
    """
    bfa.set_vad(vad=True, noise=params.get("vad_noise", True),
                trails=params.get("vad_trails", True),
                breath=bool(breath and params.get("vad_breath", False)))


def run_align(models, audio, params, report):
    wav = read_audio_bytes(audio)
    duration = wav.shape[1] / SAMPLE_RATE
    segments = _clean_segments(params.get("segments"), duration)
    bfa = models.aligner(params.get("lang") or "en-us", report)
    # A SIL at each pause punctuation mark gives a pause somewhere to go; without one it is
    # absorbed into the phone before or after it. The decoder skips a SIL there is no pause for.
    bfa.phonemizer.punctuation_sil = bool(params.get("punctuation_sil", True))
    apply_vad_settings(bfa, params)
    report(f"Aligning {len(segments)} segment(s)")
    result = bfa.process_segments([{"segments": segments}], [wav])[0]
    bfa._set_audio_file(result, params.get("audio_name") or "audio.wav")
    result["duration"] = duration
    return {"vs": result, "analysis": analysis(bfa, wav, result["segments"], report)}


def run_analyze(models, audio, params, report):
    """For a `.vs.json` loaded from disk: posteriors + spectrogram, alignment untouched."""
    wav = read_audio_bytes(audio)
    bfa = models.aligner(params.get("lang") or "en-us", report)
    segments = [{"start": float(s["start"]), "end": float(s["end"])}
                for s in params.get("segments") or []]
    return {"analysis": analysis(bfa, wav, segments, report),
            "duration": wav.shape[1] / SAMPLE_RATE}


def run_transcribe(models, audio, params, report):
    wav = read_audio_bytes(audio)
    model_id = params.get("whisper_model") or DEFAULT_WHISPER
    if model_id not in dict(WHISPER_MODELS):
        raise ValueError(f"Unknown Whisper model {model_id!r}")
    pipe = models.whisper(model_id, report)
    lang = (params.get("lang") or "").split("-")[0].lower()
    kwargs = {"task": "transcribe"}
    if lang and params.get("whisper_lang_hint", True):
        kwargs["language"] = lang
    report("Transcribing")
    x = wav[0].numpy()
    try:
        out = pipe({"raw": x, "sampling_rate": SAMPLE_RATE}, return_timestamps=True,
                   generate_kwargs=kwargs)
    except ValueError:
        # Whisper does not know this language code: let it detect the language itself.
        kwargs.pop("language", None)
        out = pipe({"raw": x, "sampling_rate": SAMPLE_RATE}, return_timestamps=True,
                   generate_kwargs=kwargs)
    duration = wav.shape[1] / SAMPLE_RATE
    segments = []
    for c in out.get("chunks") or []:
        start, end = c.get("timestamp") or (None, None)
        text = (c.get("text") or "").strip()
        if not text:
            continue
        start = 0.0 if start is None else float(start)
        end = duration if end is None else min(float(end), duration)
        segments.append({"start": round(start, 3), "end": round(max(end, start), 3),
                         "text": text})
    if not segments and (out.get("text") or "").strip():
        segments = [{"start": 0.0, "end": duration, "text": out["text"].strip()}]
    return {"segments": segments, "duration": duration, "model": model_id}


def run_align_word(models, audio, params, report):
    """
    Align one word's phonemes, as they now stand (labels the annotator fixed included), inside
    a short window of the audio. The G2P is not used: the labels go in as `gold_ph`, which every
    std token is. Returns the phones' times; the browser puts them in place.
    """
    from bournemouth_aligner.standard_g2p import phoneme_inventory_gold as PI
    wav = read_audio_bytes(audio)
    duration = wav.shape[1] / SAMPLE_RATE
    labels = list(params.get("labels") or [])
    if not labels:
        raise ValueError("The word has no phonemes")
    unknown = [l for l in labels if l not in PI.TOKEN_INDEX]
    if unknown:
        raise ValueError(f"Not phoneme tokens: {unknown}")
    start = max(0.0, float(params["start"]))
    end = min(duration, float(params["end"]))
    if end - start < 0.005 * len(labels):
        raise ValueError("The window is too short for this word")
    word = params.get("word") or "word"
    tone = list(params.get("tone") or [0] * len(labels))
    seg = {"start": start, "end": end, "text": word, "words": [word],
           "gold_ph": [PI.TOKEN_INDEX[l] for l in labels], "word_num": [0] * len(labels),
           "tone": tone if len(tone) == len(labels) else [0] * len(labels)}
    bfa = models.aligner(params.get("lang") or "en-us", report)
    apply_vad_settings(bfa, params, breath=False)
    report(f"Aligning “{word}”")
    out = bfa.process_segments([{"segments": [seg]}], [wav])[0]["segments"][0]
    phones = [{"target": int(p["target_seq_idx"]), "label": p["phoneme_label"],
               "start_ms": float(p["start_ms"]), "end_ms": float(p["end_ms"])}
              for p in out["phoneme_ts"]]
    return {"phonemes": phones, "n_targets": len(labels), "start": start, "end": end}


RUNNERS = {"align": run_align, "analyze": run_analyze, "transcribe": run_transcribe,
           "align_word": run_align_word}


class JobQueue:
    """One worker thread; jobs are polled by id. Finished jobs are forgotten after an hour."""

    KEEP_SECONDS = 3600

    def __init__(self, models):
        self.models = models
        self.jobs = {}
        self.lock = threading.Lock()
        self.queue = queue.Queue()
        threading.Thread(target=self._worker, daemon=True, name="bfa-web-worker").start()

    def submit(self, kind, audio, params):
        if kind not in RUNNERS:
            raise ValueError(f"Unknown job kind {kind!r}")
        job_id = uuid.uuid4().hex
        with self.lock:
            self._expire()
            self.jobs[job_id] = {"id": job_id, "kind": kind, "state": "queued",
                                 "stage": "Waiting for the previous job", "created": time.time()}
        self.queue.put((job_id, kind, audio, params))
        return job_id

    def get(self, job_id):
        with self.lock:
            job = self.jobs.get(job_id)
            return dict(job) if job else None

    def _expire(self):
        now = time.time()
        for k in [k for k, j in self.jobs.items()
                  if j["state"] in ("done", "error") and now - j.get("finished", now)
                  > self.KEEP_SECONDS]:
            del self.jobs[k]

    def _set(self, job_id, **kw):
        with self.lock:
            if job_id in self.jobs:
                self.jobs[job_id].update(kw)

    def _worker(self):
        while True:
            job_id, kind, audio, params = self.queue.get()
            self._set(job_id, state="running", stage="Starting", started=time.time())

            def report(stage, _id=job_id):
                self._set(_id, stage=stage)

            try:
                result = RUNNERS[kind](self.models, audio, params, report)
                self._set(job_id, state="done", stage="Done", result=result,
                          finished=time.time())
            except Exception as ex:
                traceback.print_exc()
                self._set(job_id, state="error", stage="Failed",
                          error=str(ex) or ex.__class__.__name__, finished=time.time())
