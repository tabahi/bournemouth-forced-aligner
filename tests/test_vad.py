# File: tests/test_vad.py
"""Tests for the energy VAD (`bournemouth_aligner.vad`). No model is loaded."""

import math

import pytest
import torch

import sys
sys.path.append('.')
from bournemouth_aligner import vad


class TestVAD:
    """`detect_speech_segments`."""

    @staticmethod
    def _tone(seconds, sr=16000, amp=0.3, freq=220.0):
        t = torch.arange(int(seconds * sr)) / sr
        return amp * torch.sin(2 * math.pi * freq * t)

    @staticmethod
    def _silence(seconds, sr=16000, amp=1e-4):
        return amp * torch.randn(int(seconds * sr))

    def test_finds_speech_between_silences(self):
        sr = 16000
        wav = torch.cat([self._silence(1.0), self._tone(2.0), self._silence(1.0),
                         self._tone(1.5), self._silence(1.0)])
        spans = vad.detect_speech_segments(wav, sr)
        assert len(spans) == 2
        # Spans are padded by pad_ms on each side, so allow ~100 ms of slack.
        assert spans[0][0] == pytest.approx(1.0, abs=0.12)
        assert spans[0][1] == pytest.approx(3.0, abs=0.12)
        assert spans[1][0] == pytest.approx(4.0, abs=0.12)
        assert spans[1][1] == pytest.approx(5.5, abs=0.12)

    def test_short_gap_inside_speech_is_not_a_pause(self):
        # A 60 ms dip (a stop closure) must not split a word in two.
        sr = 16000
        wav = torch.cat([self._silence(0.5), self._tone(1.0), self._silence(0.06),
                         self._tone(1.0), self._silence(0.5)])
        spans = vad.detect_speech_segments(wav, sr)
        assert len(spans) == 1

    def test_stereo_is_averaged(self):
        sr = 16000
        mono = torch.cat([self._silence(0.5), self._tone(1.0), self._silence(0.5)])
        stereo = torch.stack([mono, mono], dim=0)
        assert vad.detect_speech_segments(stereo, sr) == \
               vad.detect_speech_segments(mono, sr)
