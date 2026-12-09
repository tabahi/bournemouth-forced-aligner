'''
Energy VAD: the speech spans of a waveform. A utility; the aligner does not use it.
'''

import torch


def detect_speech_segments(wav, sample_rate, frame_ms=25.0, hop_ms=10.0,
                           noise_margin_db=10.0, dynamic_range_db=40.0,
                           min_speech_ms=120.0, min_silence_ms=180.0, pad_ms=30.0):
    '''
    Energy VAD. Returns speech spans as a list of `(start_sec, end_sec)`.

    The threshold is picked per clip from the frame-energy distribution rather than being
    a fixed dB value, because the caller may hand us RMS-normalised audio, raw audio, or a
    quiet field recording:

        floor  = 10th percentile of frame energy   (the clip's own noise floor)
        peak   = 95th percentile                   (its own speech level)
        thresh = max(floor + noise_margin_db, peak - dynamic_range_db), and never above
                 `peak - 6 dB` so a clip that is nearly all speech cannot threshold its
                 own speech away.

    Then two smoothing passes, in this order: silence gaps shorter than `min_silence_ms`
    are filled (a stop closure inside a word is not a pause), and speech islands shorter
    than `min_speech_ms` are dropped (a click is not a word). Finally each span is padded
    by `pad_ms` on both sides, since energy rises after a phone's true onset.

    Args:
        wav: 1-D waveform tensor, or (C, T) - channels are averaged.
        sample_rate: samples per second.
    Returns:
        List of (start_sec, end_sec), non-overlapping and in order. An empty list means
        "no speech found"; callers should treat that as "assume all of it is speech"
        rather than as "there are zero phonemes here".
    '''
    if wav is None:
        return []
    if wav.dim() > 1:
        wav = wav.mean(dim=0)
    wav = wav.detach().float().cpu()

    n = wav.shape[0]
    total_sec = n / float(sample_rate)
    frame_len = max(1, int(frame_ms * sample_rate / 1000.0))
    hop_len = max(1, int(hop_ms * sample_rate / 1000.0))
    if n < frame_len * 2:
        return [(0.0, total_sec)] if total_sec > 0 else []

    frames = wav.unfold(0, frame_len, hop_len)                  # [F, frame_len]
    energy = frames.pow(2).mean(dim=1).clamp_min(1e-12)
    db = 10.0 * torch.log10(energy)

    floor_db = torch.quantile(db, 0.10).item()
    peak_db = torch.quantile(db, 0.95).item()
    thresh = max(floor_db + noise_margin_db, peak_db - dynamic_range_db)
    thresh = min(thresh, peak_db - 6.0)

    is_speech = (db >= thresh).tolist()
    spans = _mask_to_spans(is_speech)

    # frame index -> seconds. A frame covers [i*hop, i*hop + frame_len).
    def _t0(i):
        return i * hop_len / float(sample_rate)

    def _t1(i):
        return min(total_sec, (i * hop_len + frame_len) / float(sample_rate))

    spans = [(_t0(a), _t1(b - 1)) for a, b in spans]

    spans = _fill_short_gaps(spans, min_silence_ms / 1000.0)
    spans = [s for s in spans if (s[1] - s[0]) >= (min_speech_ms / 1000.0)]

    pad = pad_ms / 1000.0
    spans = [(max(0.0, a - pad), min(total_sec, b + pad)) for a, b in spans]
    return _fill_short_gaps(spans, 0.0)     # merge anything the padding made contiguous


def _mask_to_spans(mask):
    '''Boolean list -> list of half-open [start, end) index spans of True.'''
    spans = []
    start = None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            spans.append((start, i))
            start = None
    if start is not None:
        spans.append((start, len(mask)))
    return spans


def _fill_short_gaps(spans, min_gap_sec):
    '''Merge consecutive spans separated by less than `min_gap_sec`.'''
    if not spans:
        return []
    merged = [list(spans[0])]
    for a, b in spans[1:]:
        if a - merged[-1][1] <= min_gap_sec:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]
