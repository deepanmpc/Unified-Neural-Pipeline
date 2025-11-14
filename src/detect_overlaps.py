import torch
from pyannote.audio import Pipeline
from audio_utils import load_audio

class OverlapDetector:
    def __init__(self):
        print("[*] Loading PyAnnote Overlap Detection model…")
        
        self.pipeline = Pipeline.from_pretrained(
            "pyannote/overlapped-speech-detection",
            use_auth_token=None
        )

    def detect_overlap(self, audio_path):
       
        print(f"[*] Processing: {audio_path}")
        result = self.pipeline(audio_path)

        overlaps = []

        for segment in result.get_timeline():
            overlaps.append((segment.start, segment.end))

        print(f"[+] Detected {len(overlaps)} overlapping regions.")
        return overlaps


if __name__ == "__main__":
    detector = OverlapDetector()
    overlaps = detector.detect_overlap("clean_speech.wav")

    print("\nOverlapping Speech Regions:")
    for s, e in overlaps:
        print(f" - {s:.2f} → {e:.2f}")
