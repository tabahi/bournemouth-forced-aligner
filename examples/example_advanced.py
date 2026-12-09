

import torch
import os

from bournemouth_aligner import BFA


def example_audio_file_processing():
    """Example of single file processing usage.
    Use whisper style .json files for loading transcription.
    For batch processing, it's better to create a single Instance of BFA, and use its `process_srt_file` method for each file. 
    Using this method is not recommended for batch processing since it will create a new instance of the extractor for each file, which is inefficient."""

    model_name = "CUPE-3-en"  # a published model by name; a model on disk goes in ckpt_path="..."

    # This would typically come from your data collator
    example_paths = [
        {
            "audio": "examples/samples/LJSpeech/LJ001-0001.wav",
            "srt": "examples/samples/LJSpeech/LJ001-0001.srt.json", 
            "vs": "examples/samples/LJSpeech/LJ001-0001.vs.json", # timestamps json output
            "txg": "examples/samples/LJSpeech/LJ001-0001.TextGrid", # textgrid output for Praat
        },
        {
            "audio": "examples/samples/LJSpeech/LJ001-0002.wav",
            "srt": "examples/samples/LJSpeech/LJ001-0002.srt.json", 
            "vs": "examples/samples/LJSpeech/LJ001-0002.vs.json", # timestamps json output
            "txg": "examples/samples/LJSpeech/LJ001-0002.TextGrid" # textgrid output for Praat
        },
        # ... more paths
    ]


    # The VAD switches (all but breath on by default): vad (master), vad_noise (keep phones off
    # breath, clicks and other non-speech), vad_trails (phone ends run on over a soft tail at a
    # pause), vad_breath (label breath in pauses). Their strengths are decoder settings: here
    # trailing edges may grow by at most 200 ms instead of 500, and a breath must last 300 ms.
    extractor = BFA(model_name=model_name, lang='en-us', duration_max=10, device='cpu',
                    vad=True, vad_noise=True, vad_trails=True, vad_breath=True,
                    decoder={"vad_trail_ms": 200, "vad_breath_min_ms": 300})
    print("VAD:", extractor.vad_settings())
    # The switches can change between calls without reloading the model:
    # extractor.set_vad(breath=False)      # stop labelling breath
    # extractor.set_vad(False)             # no VAD at all



    for paths in example_paths:
        audio_path = paths["audio"]
        srt_path = paths["srt"]
        ts_out_path = paths["vs"]



        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file does not exist: {audio_path}")
    
        if not os.path.exists(srt_path):
            raise FileNotFoundError(f"SRT file does not exist: {srt_path}")

            
        timestamps_dict = extractor.process_srt_file(srt_path, audio_path, ts_out_path, extract_embeddings=False, vspt_path=None, debug=False)
    
        if timestamps_dict and paths.get("txg"):
            extractor.convert_to_textgrid(timestamps_dict, paths["txg"], include_confidence=False)

        # What the text does not cover is filled in (`fill_nonspeech`, on by default): `SIL`,
        # `noise` and, with vad_breath, `breath` entries, all `inserted: True` and in no word.
        for seg in (timestamps_dict or {}).get("segments", []):
            for e in seg["phoneme_ts"]:
                if e.get("inserted"):
                    kind = "breath" if e.get("auto") == "breath" else e["phoneme_label"]
                    print(f"  {kind:6s} {e['start_ms']:8.1f} - {e['end_ms']:8.1f} ms")




if __name__ == "__main__":
    torch.random.manual_seed(42)
    example_audio_file_processing()

