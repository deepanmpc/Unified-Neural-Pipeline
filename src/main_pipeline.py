import argparse
import os
import tempfile
import shutil
from extract_speech import SpeechExtractor
from denoise_audio import AudioDenoiser
from detect_overlaps import OverlapDetector
from separate_speech import separate_file
from restore_audio import AudioRestorer
from recognize_speaker import ECAPASpeakerRecognizer
from whisper_asr import transcribe
from add_punctuation import PunctuationRestorer
from detect_endpoints import EndpointDetector
from output_assembler import assemble_json
from pyannote.audio import Pipeline

def run_offline_pipeline(mixture_path, target_path):
    temp_dir = tempfile.mkdtemp(prefix="unl_")
    try:
        endpoint_detector = EndpointDetector()
        endpoints = endpoint_detector.detect_endpoints(mixture_path)

        extractor = SpeechExtractor()
        extracted = extractor.extract_speech(mixture_path, output_path=os.path.join(temp_dir, "extracted.wav"))

        denoiser = AudioDenoiser()
        clean = denoiser.denoise(extracted, output_path=os.path.join(temp_dir, "clean_speech.wav"))

        overlap_detector = OverlapDetector()
        overlaps = overlap_detector.detect_overlap(clean)

        separated_dir = os.path.join(temp_dir, "separated")
        os.makedirs(separated_dir, exist_ok=True)
        separated = separate_file(clean, out_dir=separated_dir, n_sources=2)

        restorer = AudioRestorer()
        restored_files = []
        for s in separated:
            output_path = s.replace(".wav", "_restored.wav")
            restorer.restore(s, output_path)
            restored_files.append(output_path)

        speaker_recognizer = ECAPASpeakerRecognizer()
        scores = {}
        for r in restored_files:
            similarity = speaker_recognizer.similarity(speaker_recognizer.embed(target_path), speaker_recognizer.embed(r))
            scores[r] = similarity

        punctuation_restorer = PunctuationRestorer()
        asr_results = {}
        for r in restored_files:
            result = transcribe(r)
            text = result["text"]
            punctuated_text = punctuation_restorer.restore(text)
            chunks = result.get("chunks", [])
            normalized_chunks = []
            for c in chunks:
                start_time = c.get("timestamp", (0.0, 0.0))[0] if isinstance(c.get("timestamp", None), (list, tuple)) else c.get("start", 0.0)
                end_time = c.get("timestamp", (0.0, 0.0))[1] if isinstance(c.get("timestamp", None), (list, tuple)) else c.get("end", 0.0)
                normalized_chunks.append({
                    "start": start_time,
                    "end": end_time,
                    "text": c.get("text", ""),
                    "confidence": c.get("confidence", 0.0)
                })
            asr_results[os.path.basename(r)] = normalized_chunks

        diarization_pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization")
        diarization = diarization_pipeline(mixture_path)
        timeline = []
        for turn, track, speaker in diarization.itertracks(yield_label=True):
            timeline.append({"start": turn.start, "end": turn.end, "cluster": speaker})

        diarization_file = "diarization.json"
        assemble_json(timeline, asr_results, scores, target_label="Target", out_json=diarization_file)

        best_file = max(scores.items(), key=lambda x: x[1])[0] if scores else None
        target_output = "target_speaker.wav"
        if best_file:
            shutil.copy(best_file, target_output)

        return diarization_file, target_output

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mixture", "-m", required=True, help="Path to mixture audio file")
    parser.add_argument("--target", "-t", required=True, help="Path to target speaker sample")
    args = parser.parse_args()

    run_offline_pipeline(args.mixture, args.target)

if __name__ == "__main__":
    main()
