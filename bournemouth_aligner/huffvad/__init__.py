"""
huffvad: a small frame classifier BFA uses to tell speech from everything else.

For every 5 ms frame on BFA's grid (frame k covers [5k, 5k + 5) ms) it gives calibrated log
probabilities of four classes: `speech`, `silence`, `human` (non-speech sounds of the body,
mostly breath) and `nonhuman` (clicks, bumps, background noise). It is non-causal, sees
+-1.28 s around each frame, has 129k parameters, and runs on any input gain: the audio is scaled
so its 95th-percentile 5 ms RMS is fixed before the features are taken. Its speech vs
non-speech decision is the reliable one; the line between `silence` and `nonhuman` is soft.

The checkpoint ships with the package (`huffvad.pt`, about 0.5 MB). Inputs are 16 kHz mono.

    from bournemouth_aligner.huffvad import frame_logprobs
    lp = frame_logprobs(wav)          # [ceil(N / 80), 4] torch.float32
    L = nonspeech_log_odds(lp)        # log P(not speech) - log P(speech), per frame

Long audio is processed in chunks of `CHUNK_FRAMES` frames with `MARGIN` frames of context on
each side, which covers the network's receptive field, so the result does not depend on the
chunking and memory stays flat; the gain is still set from the whole input.
"""
import os
import threading

import torch
import torch.nn as nn
import torch.nn.functional as F

CLASSES = ("speech", "silence", "human", "nonhuman")
SPEECH, SILENCE, HUMAN, NONHUMAN = range(4)
SR = 16000
HOP = 80                    # samples per frame (5 ms)
WIN = 640                   # 40 ms Hann window
N_FFT = 1024
N_BINS = N_FFT // 2 + 1
N_PITCH = 4                 # input channels the network keeps for pitch features; fed zeros
REF_RMS = 0.1
CHUNK_FRAMES = 6000         # 30 s
MARGIN = 256                # > the 255 frames of context on each side
CHECKPOINT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "huffvad.pt")


class _ChannelNorm(nn.Module):
    """LayerNorm over the channels of [B, C, T], per frame."""
    def __init__(self, c):
        super().__init__()
        self.ln = nn.LayerNorm(c)

    def forward(self, x):
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class _ResBlock(nn.Module):
    def __init__(self, c, dilation, dropout):
        super().__init__()
        self.norm = _ChannelNorm(c)
        self.conv = nn.Conv1d(c, c, 3, padding=dilation, dilation=dilation)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.drop(self.conv(F.gelu(self.norm(x))))


class HuffVAD(nn.Module):
    """Learned bands over the log spectrum, then a non-causal dilated residual Conv1d stack."""

    def __init__(self, bands=48, channels=64, dilations=(1, 2, 4, 8, 16, 32, 64, 128),
                 dropout=0.1, n_classes=4, use_pitch=False):
        super().__init__()
        if use_pitch:
            raise ValueError("this build of huffvad has no pitch features")
        self.config = dict(bands=bands, channels=channels, dilations=list(dilations),
                           dropout=dropout, n_classes=n_classes, use_pitch=False)
        self.register_buffer("s_mean", torch.zeros(N_BINS))
        self.register_buffer("s_std", torch.ones(N_BINS))
        self.register_buffer("cal_temp", torch.ones(()))
        self.register_buffer("cal_bias", torch.zeros(n_classes))
        self.register_buffer("log_prior", torch.zeros(n_classes))
        self.bands = nn.Conv1d(N_BINS, bands, 1)
        self.inp = nn.Conv1d(bands + N_PITCH, channels, 1)
        self.blocks = nn.ModuleList(_ResBlock(channels, d, dropout) for d in dilations)
        self.norm = _ChannelNorm(channels)
        self.head = nn.Conv1d(channels, n_classes, 1)

    def forward(self, S):
        """S [B, T, 513] log magnitudes -> calibrated log-probabilities [B, T, n_classes]."""
        s = ((S - self.s_mean) / self.s_std).transpose(1, 2)
        x = self.bands(s)
        x = torch.cat([x, x.new_zeros(x.shape[0], N_PITCH, x.shape[2])], 1)
        x = self.inp(x)
        for b in self.blocks:
            x = b(x)
        logits = self.head(F.gelu(self.norm(x))).transpose(1, 2)
        return torch.log_softmax(logits / self.cal_temp + self.cal_bias, -1)


_MODELS = {}
_LOCK = threading.Lock()


def load_model(device: "str | torch.device" = "cpu"):
    """The packaged model on `device`, loaded once per device."""
    key = str(torch.device(device))
    with _LOCK:
        if key not in _MODELS:
            ck = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
            m = HuffVAD(**ck["config"])
            m.load_state_dict(ck["state_dict"])
            _MODELS[key] = m.to(device).eval()
        return _MODELS[key]


def n_frames(n_samples):
    return -(-int(n_samples) // HOP)


def _normalise_gain(wav):
    """Scale so the input's 95th-percentile 5 ms RMS is REF_RMS."""
    T = wav.shape[-1] // HOP
    if T == 0:
        return wav
    rms = wav[: T * HOP].view(T, HOP).pow(2).mean(1).sqrt()
    ref = torch.quantile(rms, 0.95) if T <= 16_000_000 else rms.sort().values[int(0.95 * (T - 1))]
    return wav * (REF_RMS / ref) if ref > 0 else wav


@torch.no_grad()
def frame_logprobs(wav, device=None, model=None):
    """
    wav: 1-D (or [1, N]) float waveform at 16 kHz, any gain. Returns calibrated log
    probabilities [ceil(N / 80), 4] (float32, on `device`, default the wav's device), in the
    order of `CLASSES`.
    """
    wav = torch.as_tensor(wav).float().flatten()
    device = torch.device(device) if device is not None else wav.device
    model = model or load_model(device)
    wav = wav.to(device)
    T = n_frames(wav.shape[0])
    if T == 0:
        return torch.zeros(0, len(CLASSES), device=device)
    wav = _normalise_gain(wav)
    # Frame k is centred on sample 80k + 40: the STFT of wav[40:] with centre padding, as
    # windows of a reflect-padded copy, so any run of frames can be taken on its own.
    x = wav[40:]
    need = (T - 1) * HOP + 1
    if x.shape[0] < need:
        x = F.pad(x, (0, need - x.shape[0]))
    pad = N_FFT // 2
    mode = "reflect" if x.shape[0] > pad else "constant"
    xp = F.pad(x[None, None], (pad, pad), mode=mode)[0, 0]
    window = torch.hann_window(WIN, device=device)

    def spec(f0, f1):
        seg = xp[f0 * HOP:(f1 - 1) * HOP + N_FFT]
        S = torch.stft(seg, N_FFT, HOP, WIN, window, center=False, return_complex=True)
        return S.abs().clamp_min(1e-5).log().transpose(0, 1)     # [f1 - f0, 513]

    out = torch.empty(T, len(CLASSES), device=device)
    for c0 in range(0, T, CHUNK_FRAMES):
        c1 = min(T, c0 + CHUNK_FRAMES)
        a, b = max(0, c0 - MARGIN), min(T, c1 + MARGIN)
        lp = model(spec(a, b)[None])[0]
        out[c0:c1] = lp[c0 - a:c1 - a]
    return out


def nonspeech_log_odds(logprobs):
    """log P(not speech) - log P(speech) per frame, from `frame_logprobs`' output."""
    return torch.logsumexp(logprobs[:, 1:], dim=-1) - logprobs[:, SPEECH]
