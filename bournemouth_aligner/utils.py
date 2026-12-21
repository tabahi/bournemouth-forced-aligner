'''
Convert ts output dict to textgrid that can be imported into Praat
'''


import math

import torch


def read_audio(path):
    """
    Read an audio file as a float32 `[channels, samples]` tensor and its sample rate.

    soundfile comes first: its wheels bundle libsndfile on every platform, so WAV, FLAC, OGG
    and MP3 load with no system packages and no GPU-specific build. torchaudio.load is the
    fallback for anything else (m4a, aac, video containers); it needs torchcodec and the FFmpeg
    shared libraries, which is why it is not the first choice.
    """
    import soundfile as sf
    try:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        return torch.from_numpy(data.T.copy()), sr
    except sf.LibsndfileError as sf_error:
        try:
            import torchaudio
            return torchaudio.load(path)
        except Exception as ta_error:
            raise RuntimeError(
                f"cannot read {path}: soundfile reads WAV, FLAC, OGG and MP3 ({sf_error}); "
                f"other formats need torchcodec and FFmpeg ({ta_error}). Convert the file to "
                f"WAV, or `pip install \"bournemouth-forced-aligner[audio]\"` and install "
                f"FFmpeg.") from ta_error


def weighted_pool_embeddings(embeddings, log_probs, framestamps):
    """
    Average Weighted by confidence embeddings over frame ranges for each phoneme timestamp.
    
    Args:
        embeddings: Tensor of shape [T, D] where T is number of frames and D is embedding dimension
        log_probs:  log_probs: Log probabilities [T, C], can pass either phoneme or group log_probs
        timestamps: List of tuples (phoneme_id, start_frame, end_frame, start_ms, end_ms)
    
    Returns:
        pooled_embeddings: Tensor of shape [N, D] where N is length of timestamps
    """
    if len(framestamps) == 0:
        return torch.empty(0, embeddings.shape[1], device=embeddings.device)
    
    assert embeddings.dim() == 2, "Embeddings should be of shape [T, D] remove the batch dim"
    assert log_probs.shape[0] == embeddings.shape[0], "Log probabilities and embeddings must have the same number of frames"

    probs = torch.exp(log_probs.to(embeddings.device))
    pooled_embeddings = []
    
    for framestamp in framestamps:
        phoneme_id, start_frame, end_frame,  = framestamp[:3]  # Ignore start_ms and end_ms for pooling
        # Clamp frame indices to valid range
        start_frame = max(0, int(start_frame))
        end_frame = min(embeddings.shape[0], int(end_frame))
        
        if start_frame < end_frame:
            # Get segment embeddings and confidence weights
            segment_embeddings = embeddings[start_frame:end_frame]  # Shape: [num_frames, D]
            confidence_weights = probs[start_frame:end_frame, phoneme_id]  # Shape: [num_frames]
            
            # Compute weighted average
            # Expand weights to match embedding dimensions: [num_frames, 1] 
            weights_expanded = confidence_weights.unsqueeze(1)  # Shape: [num_frames, 1]
            
            # Weighted sum: multiply each embedding by its confidence weight
            weighted_embeddings = segment_embeddings * weights_expanded  # Shape: [num_frames, D]
            
            # Sum along frame dimension and normalize by total weight
            sum_weights = confidence_weights.sum()  # Scalar
            if sum_weights > 0:
                pooled_embedding = weighted_embeddings.sum(dim=0) / sum_weights  # Shape: [D]
            else:
                # Fallback to uniform average if all weights are zero
                pooled_embedding = segment_embeddings.mean(dim=0)  # Shape: [D]
                
            pooled_embeddings.append(pooled_embedding)
        else:
            # Handle edge case where start_frame >= end_frame
            # Use a zero embedding or the closest frame
            if start_frame < embeddings.shape[0]:
                pooled_embeddings.append(embeddings[start_frame])
            else:
                # If completely out of bounds, use zero embedding
                pooled_embeddings.append(torch.zeros(embeddings.shape[1], device=embeddings.device))
    
    # Stack all pooled embeddings
    pooled_embeddings = torch.stack(pooled_embeddings, dim=0)  # Shape: [N, D]
    
    return pooled_embeddings

def _calculate_confidences(log_probs, framestamps):
    """
    Per-phone confidence: the highest posterior the model puts on that phone anywhere inside
    its own segment.

    The PEAK, not the mean, because of the shape the model is trained to produce. p3cupe holds
    a phone's posterior at 1.0 across the interior of its segment and brings it down to exactly
    0.5 at each of its two boundaries, where the neighbouring phone rises through 0.5 - that
    crossing is how the boundary is represented at all. So the frames at both ends of every
    segment are uncertain BY DESIGN, and an average over the segment measures those ramps as
    much as it measures the phone: it reads a short phone, which is nearly all ramp, as far
    less confident than a long one of identical quality. The peak is the quantity the training
    target actually pins at 1.0.

    Note that these numbers are NOT comparable with a CTC model's. CTC produces a near-one-hot
    spike per phone, so its confidences sit close to 1.0; this loss deliberately does not
    saturate (its target distribution has entropy), so a well-aligned phone can read well below
    0.5. Compare against other segments from the same checkpoint, not against an absolute.

    Args:
        log_probs: Log probabilities [T, C]
        framestamps: List of (phoneme_id, start_frame, end_frame, target_seq_idx) tuples.
            Frames may be fractional.

    Returns:
        The same tuples with the confidence appended.
    """
    probs = torch.exp(log_probs)
    n_frames, n_classes = probs.shape
    updated_tuples = []

    for phoneme_id, start_frame, end_frame, target_seq_idx in framestamps:
        start = max(0, min(int(start_frame), n_frames - 1))
        end = max(start + 1, min(int(math.ceil(float(end_frame))), n_frames))
        if phoneme_id < n_classes:
            confidence = float(probs[start:end, phoneme_id].max())
        else:
            confidence = 0.0
        updated_tuples.append((phoneme_id, start_frame, end_frame, target_seq_idx, confidence))

    return updated_tuples

def convert_to_ms(framestamps, spectral_length, start_offset_time, wav_len, sample_rate,
                  frame_stride_samples=None):
    '''
    Args:
        framestamps: List of tuples (phoneme_id, start_frame, end_frame, target_seq_idx, confidence)
        spectral_length: Number of spectral frames (int)
        start_time: Start time of the segment in seconds, used to offset the timestamps
        wav_len: Length of the audio segment in samples, used to estimate the duration per spectral-frame
        sample_rate: Sample rate of the audio, used to convert frames to milliseconds
    Returns:
        updated_tuples: List of tuples (phoneme_id, start_frame, end_frame, target_seq_idx, confidence, start_ms, end_ms)
    '''
    # Frames advance at a FIXED rate: the feature extractor's total conv stride (80 samples
    # = 5 ms for p3cupe). Dividing the clip duration by the frame count is not the same
    # thing - the windows cover slightly less than the whole clip, so that form drifts by
    # tens of ms over a 10 s clip. Pass `frame_stride_samples` to get the exact mapping.
    if frame_stride_samples:
        duration_per_frame = frame_stride_samples / sample_rate
    else:
        duration_in_seconds = wav_len / sample_rate
        duration_per_frame = duration_in_seconds / spectral_length if spectral_length > 0 else 0

    updated_tuples = []
    for phoneme_id, start_frame, end_frame, target_seq_idx, confidence in framestamps:
        # Calculate start and end times in seconds
        start_sec = start_offset_time + (start_frame * duration_per_frame)
        end_sec = start_offset_time + (end_frame * duration_per_frame)
        # Convert to milliseconds
        start_ms = start_sec * 1000
        end_ms = end_sec * 1000

        updated_tuples.append((phoneme_id, start_frame, end_frame, target_seq_idx, confidence, start_ms, end_ms))

    return updated_tuples
    
    
_TG_TOKEN_RE = None


def read_textgrid(path):
    """
    Read a Praat TextGrid, in the long or the short text format, UTF-8 or UTF-16.

    Returns a list of tiers in file order, each a dict:
        name       the tier's name
        class      "IntervalTier" or "TextTier"
        intervals  `(start_s, end_s, label)` for an IntervalTier; `(time_s, time_s, label)`
                   for each point of a TextTier
    Binary TextGrids are not read: save the file as text from Praat.
    """
    import re
    global _TG_TOKEN_RE
    if _TG_TOKEN_RE is None:
        # A quoted string ("" is an escaped quote), a flag, a number; the `[1]` indices and
        # the `key =` words of the long format are skipped.
        _TG_TOKEN_RE = re.compile(r'"((?:[^"]|"")*)"|(\[\s*\d*\s*\])|<(exists|absent)>|'
                                  r'(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)|(!.*)')
    with open(path, 'rb') as f:
        raw = f.read()
    if raw.startswith(b'ooBinaryFile'):
        raise ValueError(f"{path}: a binary TextGrid. Save it as a text file from Praat.")
    if raw[:2] in (b'\xff\xfe', b'\xfe\xff'):
        text = raw.decode('utf-16')
    else:
        try:
            text = raw.decode('utf-8-sig')
        except UnicodeDecodeError:
            text = raw.decode('latin-1')

    tokens = []
    for m in _TG_TOKEN_RE.finditer(text):
        string, index, flag, number, comment = m.groups()
        if string is not None:
            tokens.append(string.replace('""', '"'))
        elif flag is not None:
            tokens.append(flag)
        elif number is not None:
            tokens.append(float(number))
    if len(tokens) < 2 or tokens[0] != "ooTextFile" or tokens[1] != "TextGrid":
        raise ValueError(f"{path}: not a Praat TextGrid text file")

    pos = 2

    def take():
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError(f"{path}: the TextGrid ends early")
        pos += 1
        return tokens[pos - 1]

    take(), take()                                   # file xmin, xmax
    if take() != "exists":
        return []
    tiers = []
    for _ in range(int(take())):
        tier_class, name = take(), take()
        take(), take()                               # tier xmin, xmax
        intervals = []
        for _ in range(int(take())):
            if tier_class == "IntervalTier":
                start, end, label = take(), take(), take()
            else:
                start = take()
                end, label = start, take()
            intervals.append((float(start), float(end), str(label)))
        tiers.append({"name": str(name), "class": str(tier_class), "intervals": intervals})
    return tiers


def _tg_escape(label):
    """A TextGrid string: Praat doubles a double quote."""
    return str(label).replace('"', '""')


def _tg_tier(name, items, xmax):
    """
    One IntervalTier from `(start_s, end_s, label)` items. Praat needs the intervals to tile
    the whole file, so gaps become empty intervals and an overlap is cut at the earlier end.
    """
    lines = []
    snap = 1e-3                    # a gap this short is rounding, not a pause: close it
    intervals, cur = [], 0.0
    for start, end, label in sorted(items, key=lambda x: x[0]):
        start = cur if start < cur + snap else start
        end = min(end, xmax)
        if end <= start:
            continue
        if start > cur:
            intervals.append((cur, start, ""))
        intervals.append((start, end, label))
        cur = end
    if intervals and cur > xmax - snap:
        intervals[-1] = (intervals[-1][0], xmax, intervals[-1][2])
    elif cur < xmax:
        intervals.append((cur, xmax, ""))
    lines += ['        class = "IntervalTier"', f'        name = "{_tg_escape(name)}"',
              '        xmin = 0', f'        xmax = {xmax}',
              f'        intervals: size = {len(intervals)}']
    for i, (start, end, label) in enumerate(intervals, 1):
        lines += [f'        intervals [{i}]:', f'            xmin = {start}',
                  f'            xmax = {end}', f'            text = "{_tg_escape(label)}"']
    return lines


def dict_to_textgrid(data, output_file=None, include_confidence=False, xmax=None,
                     extra_tiers=None):
    """
    Convert an aligner output dict to a Praat TextGrid, with every segment in it.

    Tiers: phonemes, words and groups (each only when the output has it), then `extra_tiers`.
    With `include_confidence` the words tier comes first and every label carries its
    confidence, e.g. "a (0.93)".

    Args:
        data (dict): aligner output, with `segments` holding `phoneme_ts` / `words_ts` /
            `group_ts`.
        output_file (str, optional): Output file path. If None, returns the string.
        include_confidence (bool): append each interval's confidence to its label.
        xmax (float, optional): the file's duration in seconds, e.g. the audio's. Default: the
            last end time in the output.
        extra_tiers (list, optional): `(name, [(start_s, end_s, label), ...])` tiers to append,
            e.g. the transcription tier the alignment was made from.

    Returns:
        str: TextGrid content if output_file is None, otherwise writes to file
    """
    segments = data['segments']
    if not segments:
        raise ValueError("No segments found in data")

    def joined(items):
        """`phoneme_ts` with each "-" entry (the second token of one phoneme) joined to the
        entry it continues, if nothing lies between them. Confidence: the mean of the two."""
        out = []
        for it in items:
            prev = out[-1] if out else None
            if (it.get('ipa_label') == '-' and prev is not None and not prev.get('inserted')
                    and abs(it['start_ms'] - prev['end_ms']) < 1.0):
                conf = ((prev.get('confidence') or 0.0) + (it.get('confidence') or 0.0)) / 2
                out[-1] = dict(prev, end_ms=it['end_ms'], confidence=conf)
            else:
                out.append(it)
        return out

    def label_of(item, key):
        label = item.get(key)
        if label is None and key == 'ipa_label':
            label = item.get('phoneme_label', '')
        if include_confidence:
            label = f"{label} ({(item.get('confidence') or 0.0):.2f})"
        return label

    def collect(ts_key, label_key):
        return [(it['start_ms'] / 1000.0, it['end_ms'] / 1000.0, label_of(it, label_key))
                for seg in segments
                for it in (joined(seg.get(ts_key) or []) if ts_key == 'phoneme_ts'
                           else seg.get(ts_key) or [])]

    tiers = [("phonemes", collect('phoneme_ts', 'ipa_label')),
             ("words", collect('words_ts', 'word')),
             ("groups", collect('group_ts', 'group_label'))]
    if include_confidence:
        tiers = [tiers[1], tiers[0], tiers[2]]
    tiers = [t for t in tiers if t[1]] + list(extra_tiers or [])

    ends = [e for _, items in tiers for _, e, _ in items]
    ends += [seg.get('end', 0) or 0 for seg in segments]
    end = max(ends + [xmax or 0, 0.001])

    lines = ['File type = "ooTextFile"', 'Object class = "TextGrid"', '',
             'xmin = 0', f'xmax = {end}', 'tiers? <exists>', f'size = {len(tiers)}',
             'item []:']
    for n, (name, items) in enumerate(tiers, 1):
        lines.append(f'    item [{n}]:')
        lines += _tg_tier(name, items, end)
    result = '\n'.join(lines) + '\n'

    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(result)
        print(f"TextGrid saved to {output_file}")
    else:
        return result


def dict_to_textgrid_with_confidence(data, output_file=None, include_confidence=True):
    """`dict_to_textgrid` with confidences in the labels (kept for old callers)."""
    return dict_to_textgrid(data, output_file=output_file,
                            include_confidence=include_confidence)


def detect_device_automatically():
    if torch.cuda.is_available():
        return 'cuda'
    elif torch.backends.mps.is_available():
        return 'mps'
    else:
        return 'cpu'


# ---------------------------------------------------------------------------
# Mel-spectrogram + phoneme alignment visualisation
# ---------------------------------------------------------------------------

def plot_mel_alignment(mel, phoneme_ts, save_path="mel_alignment.png",
                       segment_start_ms=0.0, title=None, width=20, height=5):
    """
    Plot a mel spectrogram with phoneme boundary markers and IPA labels.

    Args:
        mel (Tensor): Mel spectrogram of shape (T, mel_bins).
        phoneme_ts (list[dict]): Phoneme timestamp list from the alignment output,
            each dict having at least ``ipa_label``, ``start_ms``, ``end_ms``,
            and ``confidence``.
        save_path (str): Destination file path (.png or any matplotlib-supported format).
        segment_start_ms (float): Offset in ms to subtract from timestamps so they
            are relative to the mel tensor start.  Pass
            ``segment['start'] * 1000`` when the timestamps are absolute.
        title (str | None): Optional figure title.  Auto-generated when None.

    Returns:
        str: The path the figure was saved to.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    assert mel.dim() == 2, f"Expected 2D mel tensor (T, mel_bins), got shape {tuple(mel.shape)}"

    T, mel_bins = mel.shape
    mel_np = mel.cpu().numpy().T  # (mel_bins, T) — imshow convention

    # Derive frames-per-ms from the tensor length and the timestamp span
    if phoneme_ts:
        span_ms = phoneme_ts[-1]['end_ms'] - segment_start_ms
        if span_ms > 0:
            frames_per_ms = T / span_ms
        else:
            frames_per_ms = T / max(phoneme_ts[-1]['end_ms'], 1.0)
    else:
        frames_per_ms = 1.0

    def ms_to_frame(ms):
        return (ms - segment_start_ms) * frames_per_ms

    fig, ax = plt.subplots(figsize=(max(width, T // 40), height))

    im = ax.imshow(mel_np, aspect='auto', origin='lower',
                   cmap='Spectral', interpolation='nearest')
    plt.colorbar(im, ax=ax, label='Log magnitude')
    ax.set_ylabel('Mel bin')
    ax.set_xlabel('Frame')

    if title is None:
        n_ph = len(phoneme_ts)
        title = f"Mel spectrogram with phoneme alignment  ({n_ph} phonemes)"
    ax.set_title(title)

    # ---- draw boundaries and labels ----------------------------------------
    prev_end_frame = None
    for ph in phoneme_ts:
        start_frame = ms_to_frame(ph['start_ms'])
        end_frame   = ms_to_frame(ph['end_ms'])
        label       = ph.get('ipa_label') or ph.get('phoneme_label', '?')
        confidence  = ph.get('confidence', 1.0)
        if confidence is None:              # an inserted SIL / noise entry
            confidence = 1.0

        # Boundary line at phoneme start (skip very first)
        if prev_end_frame is not None:
            ax.axvline(x=start_frame, color="#b10000", linewidth=1.2, alpha=0.85)

        # Width of this phoneme in frames
        width = max(end_frame - start_frame, 1)
        centre = start_frame + width / 2

        # Confidence-based background / font colour
        if confidence > 0.9:
            facecolor = '#000000'   # black
            fontcolor = 'white'
        elif confidence > 0.6:
            facecolor = '#404040'   # dark gray
            fontcolor = 'white'
        elif confidence > 0.1:
            facecolor = '#c0c0c0'   # light gray
            fontcolor = 'black'
        else:
            facecolor = '#ffffff'   # white
            fontcolor = 'black'

        # Only annotate if the segment is at least 3 frames wide
        if width >= 3:
            ax.text(centre, mel_bins * 0.9, label,
                    ha='center', va='top', fontsize=9, fontweight='bold',
                    color=fontcolor,
                    bbox=dict(boxstyle='round,pad=0.2',
                              facecolor=facecolor, alpha=0.9, linewidth=0))
        else:
            # Narrow phoneme — place label above the top of the plot
            ax.text(centre, mel_bins * 0.92, label,
                    ha='center', va='bottom', fontsize=7, fontweight='bold',
                    color=fontcolor,
                    bbox=dict(boxstyle='round,pad=0.2',
                              facecolor=facecolor, alpha=0.9, linewidth=0))

        prev_end_frame = end_frame

    # ---- legend ------------------------------------------------------------
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#000000', label='>0.9 confidence'),
        Patch(facecolor='#404040', label='>0.6 confidence'),
        Patch(facecolor='#c0c0c0', label='>0.1 confidence', edgecolor='gray'),
        Patch(facecolor='#ffffff', label='≤0.1 confidence', edgecolor='gray'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=8, framealpha=0.75)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    return save_path