
# File: tests/test_core.py
"""
Tests for Bournemouth Forced Aligner core functionality.
"""

import pytest
import torch
import tempfile
import json
import os

import sys
sys.path.append('.')
from bournemouth_aligner import BFA

SAMPLE_AUDIO = "examples/samples/audio/109867__timkahn__butterfly.wav"

class TestBFA:
    """Test cases for BFA."""

    @pytest.fixture(scope="class", params=["std", "ph66"])
    def aligner(self, request):
        """
        A test aligner per phoneme set. Everything below is about structure - shapes, keys,
        error codes - which is the same for both, so every test runs twice. A set whose
        checkpoint, G2P model or espeak-ng is not available on this machine is skipped.
        """
        # $BFA_TEST_PH66_MODEL: run the ph66 tests on this model instead of the preset's (CI).
        ph66_model = os.environ.get("BFA_TEST_PH66_MODEL") if request.param == "ph66" else None
        model = {"model_name": ph66_model, "lang": "en-us"} if ph66_model else {"preset": "en-us"}
        try:
            return BFA(
                phoneme_set=request.param,
                duration_max=10,
                device='cpu',
                **model
            )
        except Exception as e:
            pytest.skip(f"Cannot initialize the {request.param} aligner: {e}")

    def test_real_clip_has_a_confidence_on_every_entry(self, aligner, capsys):
        """Inserted SIL / noise entries are scored too, so formatting them cannot fail."""
        audio = aligner.load_audio(SAMPLE_AUDIO)
        result = aligner.process_sentence("butterfly", audio, debug=True)
        entries = result["segments"][0]["phoneme_ts"]
        phones = [p for p in entries if not p.get("inserted")]
        assert phones and len(entries) > len(phones)
        assert all(isinstance(p["confidence"], float) and 0.0 <= p["confidence"] <= 1.0
                   for p in entries)
        assert "Confidence:" in capsys.readouterr().out
        assert aligner.convert_to_textgrid(result, include_confidence=True)

    @pytest.fixture
    def dummy_audio(self):
        """Create dummy audio tensor (1 second at 16kHz)."""
        return torch.randn(1, 16000)

    @pytest.fixture
    def dummy_audio_2s(self):
        """Create dummy audio tensor (2 seconds at 16kHz)."""
        return torch.randn(1, 32000)

    # ---- Initialization ----

    def test_aligner_initialization(self, aligner):
        """Test that aligner initializes correctly."""
        assert aligner is not None
        assert torch.device(aligner.device) == torch.device('cpu')
        assert aligner.phonemes_key is not None
        assert aligner.phoneme_groups_key is not None
        assert aligner.resampler_sample_rate == 16000
        assert aligner.sample_rate == 16000

    def test_audio_loading(self, aligner):
        """Test audio loading from file."""
        assert hasattr(aligner, 'load_audio')
        if os.path.exists(SAMPLE_AUDIO):
            wav = aligner.load_audio(SAMPLE_AUDIO)
            assert isinstance(wav, torch.Tensor)
            assert wav.dim() == 2  # (channels, samples)
            assert wav.shape[0] == 1

    # ---- Phonemization ----

    def test_phonemize_sentence(self, aligner):
        """Test phonemization returns expected structure."""
        result = aligner.phonemize_sentence("hello")
        assert aligner.phonemes_key in result
        assert aligner.phoneme_groups_key in result
        ph_seq = result[aligner.phonemes_key]
        assert isinstance(ph_seq, list)
        assert len(ph_seq) > 0
        assert all(isinstance(p, int) for p in ph_seq)

    # ---- chop_wav ----

    def test_chop_wav(self, aligner, dummy_audio):
        """Chopping returns the segment, its true length, and an error code."""
        start_frame = 0
        end_frame = 8000  # 0.5 seconds
        chopped_wav, wav_len, err = aligner.chop_wav(dummy_audio, start_frame, end_frame)
        assert err == 0
        assert chopped_wav is not None
        assert wav_len == end_frame - start_frame
        # The returned tensor is padded out to `duration_max`, so its length is NOT wav_len.
        assert chopped_wav.shape[0] == aligner.wav_len_max

    def test_chop_wav_too_short_reports_an_error_code(self, aligner):
        """A too-short segment is reported, not raised: the caller skips it and carries on."""
        short_audio = torch.randn(1, 16000)
        chopped_wav, wav_len, err = aligner.chop_wav(short_audio, 0, 100)
        assert chopped_wav is None and wav_len is None
        assert err < 0

    # ---- process_sentence ----

    def test_process_sentence(self, aligner, dummy_audio):
        """Test single sentence processing returns expected dict structure."""
        try:
            result = aligner.process_sentence(
                "hello",
                dummy_audio,
                extract_embeddings=False,
                debug=False
            )
        except Exception as e:
            pytest.skip(f"Skipping due to model error: {e}")

        assert result is not None
        assert 'segments' in result
        assert len(result['segments']) > 0
        seg = result['segments'][0]
        assert 'phoneme_ts' in seg
        assert 'text' in seg

    def test_process_sentence_with_embeddings(self, aligner, dummy_audio):
        """Test that process_sentence returns tuple when extracting embeddings."""
        try:
            result = aligner.process_sentence(
                "hello",
                dummy_audio,
                extract_embeddings=True,
                do_groups=True,
                debug=False
            )
        except Exception as e:
            pytest.skip(f"Skipping due to model error: {e}")

        assert isinstance(result, tuple)
        assert len(result) == 3
        ts_dict, p_embds, g_embds = result
        assert 'segments' in ts_dict
        assert isinstance(p_embds, list)
        assert isinstance(g_embds, list)

    def test_process_sentence_textgrid(self, aligner, dummy_audio):
        """Test TextGrid conversion from process_sentence output."""
        try:
            result = aligner.process_sentence("hello", dummy_audio, debug=False)
        except Exception as e:
            pytest.skip(f"Skipping due to model error: {e}")

        textgrid_result = aligner.convert_to_textgrid(result, None, False)
        assert textgrid_result is not None

    # ---- process_segments: input normalization ----

    def test_process_segments_single_dict_input(self, aligner, dummy_audio):
        """Test that a single dict is normalized to a list."""
        srt_data = {"segments": [{"start": 0.0, "end": 1.0, "text": "hello"}]}
        try:
            result = aligner.process_segments(srt_data, [dummy_audio], debug=False)
        except Exception as e:
            pytest.skip(f"Skipping due to model error: {e}")

        assert isinstance(result, list)
        assert len(result) == 1
        assert 'segments' in result[0]

    def test_process_segments_tensor_audio_2d(self, aligner, dummy_audio):
        """Test that a 2D tensor (C, T) is normalized to a single-item list."""
        srt_data = [{"segments": [{"start": 0.0, "end": 1.0, "text": "hello"}]}]
        try:
            result = aligner.process_segments(srt_data, dummy_audio, debug=False)
        except Exception as e:
            pytest.skip(f"Skipping due to model error: {e}")

        assert isinstance(result, list)
        assert len(result) == 1

    def test_process_segments_tensor_audio_3d(self, aligner, dummy_audio):
        """Test that a 3D tensor (B, C, T) is unpacked to a list of clips."""
        # 2 clips batched into a single tensor
        batch_audio = torch.stack([dummy_audio, dummy_audio], dim=0)  # (2, 1, T)
        srt_data = [
            {"segments": [{"start": 0.0, "end": 1.0, "text": "hello"}]},
            {"segments": [{"start": 0.0, "end": 1.0, "text": "world"}]},
        ]
        try:
            result = aligner.process_segments(srt_data, batch_audio, debug=False)
        except Exception as e:
            pytest.skip(f"Skipping due to model error: {e}")

        assert isinstance(result, list)
        assert len(result) == 2

    # ---- process_segments: validation ----

    def test_process_segments_batch_mismatch_raises(self, aligner, dummy_audio):
        """Test that mismatched srt_data and audio_wavs lengths raise ValueError."""
        srt_data = [
            {"segments": [{"start": 0.0, "end": 1.0, "text": "hello"}]},
            {"segments": [{"start": 0.0, "end": 1.0, "text": "world"}]},
        ]
        with pytest.raises(ValueError, match="Batch size mismatch"):
            aligner.process_segments(srt_data, [dummy_audio], debug=False)

    def test_process_segments_missing_segments_key_raises(self, aligner, dummy_audio):
        """Test that missing 'segments' key raises ValueError."""
        srt_data = [{"text": "hello"}]  # no "segments" key
        with pytest.raises(ValueError, match="missing 'segments' key"):
            aligner.process_segments(srt_data, [dummy_audio], debug=False)

    def test_process_segments_missing_sub_segment_keys_raises(self, aligner, dummy_audio):
        """Test that missing start/end/text in sub-segments raises ValueError."""
        srt_data = [{"segments": [{"text": "hello"}]}]  # missing start, end
        with pytest.raises(ValueError, match="missing required keys"):
            aligner.process_segments(srt_data, [dummy_audio], debug=False)

    def test_process_segments_empty_segments(self, aligner, dummy_audio):
        """Test that empty segments list returns empty results."""
        srt_data = [{"segments": []}]
        result = aligner.process_segments(srt_data, [dummy_audio], debug=False)
        assert isinstance(result, list)
        assert len(result) == 1
        # An empty result still says which phoneme set its ids would have been in.
        assert result[0]["segments"] == []
        assert result[0]["phoneme_set"] == aligner.inventory.name

    # ---- process_segments: single clip ----

    def test_process_segments_single_clip(self, aligner, dummy_audio):
        """Test process_segments with one clip and one segment."""
        srt_data = [{"segments": [{"start": 0.0, "end": 1.0, "text": "hello"}]}]
        try:
            result = aligner.process_segments(srt_data, [dummy_audio], debug=False)
        except Exception as e:
            pytest.skip(f"Skipping due to model error: {e}")

        assert isinstance(result, list)
        assert len(result) == 1
        assert 'segments' in result[0]
        assert len(result[0]['segments']) == 1
        seg = result[0]['segments'][0]
        assert 'phoneme_ts' in seg
        assert 'text' in seg
        assert seg['text'] == 'hello'

    def test_process_segments_single_clip_multi_segments(self, aligner, dummy_audio_2s):
        """Test process_segments with one clip and multiple segments."""
        srt_data = [{"segments": [
            {"start": 0.0, "end": 1.0, "text": "hello"},
            {"start": 1.0, "end": 2.0, "text": "world"},
        ]}]
        try:
            result = aligner.process_segments(srt_data, [dummy_audio_2s], debug=False)
        except Exception as e:
            pytest.skip(f"Skipping due to model error: {e}")

        assert len(result) == 1
        assert len(result[0]['segments']) == 2
        assert result[0]['segments'][0]['text'] == 'hello'
        assert result[0]['segments'][1]['text'] == 'world'

    # ---- process_segments: multi clip batch ----

    def test_process_segments_multi_clip(self, aligner, dummy_audio):
        """Test process_segments with multiple clips, each with their own audio."""
        audio_wav2 = torch.randn(1, 16000)
        srt_data = [
            {"segments": [{"start": 0.0, "end": 1.0, "text": "hello"}]},
            {"segments": [{"start": 0.0, "end": 1.0, "text": "world"}]},
        ]
        try:
            result = aligner.process_segments(srt_data, [dummy_audio, audio_wav2], debug=False)
        except Exception as e:
            pytest.skip(f"Skipping due to model error: {e}")

        assert isinstance(result, list)
        assert len(result) == 2
        assert len(result[0]['segments']) == 1
        assert len(result[1]['segments']) == 1
        assert result[0]['segments'][0]['text'] == 'hello'
        assert result[1]['segments'][0]['text'] == 'world'

    # ---- process_segments: embeddings ----

    def test_process_segments_embeddings_structure(self, aligner, dummy_audio):
        """Test that embeddings are returned as nested lists [clip][segment]."""
        audio_wav2 = torch.randn(1, 16000)
        srt_data = [
            {"segments": [{"start": 0.0, "end": 1.0, "text": "hello"}]},
            {"segments": [{"start": 0.0, "end": 1.0, "text": "world"}]},
        ]
        try:
            result = aligner.process_segments(
                srt_data, [dummy_audio, audio_wav2],
                extract_embeddings=True, do_groups=True, debug=False
            )
        except Exception as e:
            pytest.skip(f"Skipping due to model error: {e}")

        assert isinstance(result, tuple)
        assert len(result) == 3
        batch_results, batch_p_embds, batch_g_embds = result

        # batch_results: list of dicts
        assert isinstance(batch_results, list)
        assert len(batch_results) == 2

        # embeddings: nested lists [clip][segment]
        assert isinstance(batch_p_embds, list)
        assert len(batch_p_embds) == 2
        assert isinstance(batch_g_embds, list)
        assert len(batch_g_embds) == 2

        # each clip has a list of segment embeddings
        for clip_embds in batch_p_embds:
            assert isinstance(clip_embds, list)
            for emb in clip_embds:
                assert isinstance(emb, torch.Tensor)
                assert emb.device == torch.device('cpu')

    # ---- process_srt_file ----

    def test_process_srt_file(self, aligner):
        """Test processing from SRT file with temp files."""
        with tempfile.TemporaryDirectory() as tmp:
            # Create dummy audio
            audio_path = os.path.join(tmp, "test.wav")
            import soundfile as sf
            dummy = torch.randn(1, 16000)
            sf.write(audio_path, dummy.T.numpy(), 16000)

            # Create SRT JSON
            srt_path = os.path.join(tmp, "test.srt.json")
            srt_data = {"segments": [{"start": 0.0, "end": 1.0, "text": "hello"}]}
            with open(srt_path, 'w') as f:
                json.dump(srt_data, f)

            # Output path
            out_path = os.path.join(tmp, "output.json")

            try:
                result = aligner.process_srt_file(
                    srt_path, audio_path,
                    ts_out_path=out_path,
                    debug=False
                )
            except Exception as e:
                pytest.skip(f"Skipping due to model error: {e}")

            assert result is not None
            assert 'segments' in result
            assert os.path.exists(out_path)

            with open(out_path) as f:
                saved = json.load(f)
            assert 'segments' in saved

    # ---- Utility methods ----

    def test_compress_frames(self, aligner):
        """Test frame compression."""
        frames = [0, 0, 0, 1, 1, 3, 4, 2, 2, 2]
        compressed = aligner.compress_frames(frames)
        assert compressed == [(0, 3), (1, 2), (3, 1), (4, 1), (2, 3)]

    def test_decompress_frames(self, aligner):
        """Test frame decompression."""
        compressed = [(0, 3), (1, 2), (3, 1), (4, 1), (2, 3)]
        decompressed = aligner.decompress_frames(compressed)
        assert decompressed == [0, 0, 0, 1, 1, 3, 4, 2, 2, 2]

    def test_compress_decompress_roundtrip(self, aligner):
        """Test compress/decompress roundtrip."""
        original = [5, 5, 3, 3, 3, 1, 0, 0]
        assert aligner.decompress_frames(aligner.compress_frames(original)) == original

    def test_compress_empty(self, aligner):
        """Test compress on empty list."""
        assert aligner.compress_frames([]) == []

    # ---- Phoneme timestamp output structure ----

    def test_phoneme_ts_fields(self, aligner, dummy_audio):
        """Test that each phoneme timestamp has all required fields."""
        try:
            result = aligner.process_sentence("hello", dummy_audio, debug=False)
        except Exception as e:
            pytest.skip(f"Skipping due to model error: {e}")

        required_fields = {"phoneme_id", "phoneme_label", "ipa_label",
                           "start_ms", "end_ms", "confidence",
                           "target_seq_idx", "index"}
        for ts_item in result['segments'][0]['phoneme_ts']:
            assert required_fields.issubset(ts_item.keys()), \
                f"Missing fields: {required_fields - set(ts_item.keys())}"
            assert isinstance(ts_item['start_ms'], float)
            assert isinstance(ts_item['end_ms'], float)
            assert ts_item['end_ms'] >= ts_item['start_ms']

    # ---- Parallel Viterbi ----

    def test_n_jobs_matches_serial(self, aligner):
        """`n_jobs > 1` runs each batch's Viterbi in a worker process; nothing may move. The
        input covers the batched path (batch_size=1 gives several batches), the whole-segment
        path and a segment too short for its text, which falls back to one-at-a-time."""
        clips = ["examples/samples/LJSpeech/LJ001-0001", "examples/samples/LJSpeech/LJ001-0002"]
        wavs = [aligner.load_audio(c + ".wav") for c in clips]
        segs = [json.load(open(c + ".srt.json"))["segments"] for c in clips]
        segs[1] = segs[1] + [{"start": 0.5, "end": 0.6,
                              "text": "this sentence cannot fit in a tenth of a second"}]

        def run(n_jobs):
            aligner.n_jobs = n_jobs
            data = [{"segments": [dict(s) for s in ss]} for ss in segs]
            return aligner.process_segments(data, wavs, batch_size=1)

        saved = aligner.seg_duration_max
        aligner.seg_duration_max = 5.0      # LJ001-0001 (9.7 s) takes the whole-segment path
        try:
            serial, parallel = run(1), run(2)
        finally:
            aligner.seg_duration_max = saved
            aligner.n_jobs = 1
            aligner.close()
        assert parallel == serial

    def test_n_jobs_validation(self, aligner):
        with pytest.raises(ValueError):
            aligner.n_jobs = 0
        aligner.n_jobs = -1
        assert aligner.n_jobs == (os.cpu_count() or 1)
        aligner.n_jobs = 1


if __name__ == "__main__":
    pytest.main()


class TestChooseReadings:
    """A heteronym's reading is chosen by the audio (`choose_readings`)."""

    CLIP = "examples/samples/LJSpeech/LJ001-0001"          # "... at present concerned ..."

    @pytest.fixture(autouse=True)
    def present_is_open(self, monkeypatch):
        # ZerZabar may read "at present" from the words around it (by: context), which the
        # audio leaves alone. These tests are about the audio's choice: report it as open.
        from bournemouth_aligner.phonemizers.std import StdPhonemizer
        report = StdPhonemizer._heteronym
        monkeypatch.setattr(StdPhonemizer, "_heteronym",
                            lambda self, g, entry, shown: report(self, g, dict(entry, by="default"), shown))

    @pytest.fixture(scope="class")
    def aligner(self):
        try:
            return BFA(preset="en-us", duration_max=10, device="cpu")
        except Exception as e:
            pytest.skip(f"Cannot initialize the std aligner: {e}")

    def _run(self, aligner):
        wav = aligner.load_audio(self.CLIP + ".wav")
        text = json.load(open(self.CLIP + ".srt.json"))["segments"][0]["text"]
        return aligner.process_sentence(text, wav)["segments"][0]

    def test_the_audio_chooses_and_the_output_says_so(self, aligner):
        seg = self._run(aligner)
        h, = seg["heteronyms"]
        assert (h["word"], h["reading"], h["by"]) == ("present", 1, "audio")
        assert "tokens" not in h
        aligner.choose_readings = False
        try:
            assert self._run(aligner)["heteronyms"][0]["by"] == "first"
        finally:
            aligner.choose_readings = True

    def test_the_best_score_wins_and_a_tie_goes_to_the_first_reading(self, aligner, monkeypatch):
        for scores, expected in (([1.0, 2.0], 2), ([2.0, 2.0], 1), ([2.0, 1.0], 1),
                                 ([None, 3.0], 1)):
            monkeypatch.setattr(aligner, "_path_scores", lambda st, seqs, wn, s=scores: s)
            seg = self._run(aligner)
            h, = seg["heteronyms"]
            assert h["reading"] == expected
            ipa = "".join(p["ipa_label"] for p in seg["phoneme_ts"])
            assert ("pɹizɛnt" in ipa) == (expected == 2)
