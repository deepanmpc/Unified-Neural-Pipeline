"""
speaker_recognition.py

Usage:
    python speaker_recognition.py --target target.wav --candidates_dir restored/
"""

import os
import argparse
import numpy as np
import torch
import soundfile as sf
from speechbrain.pretrained import SpeakerRecognition
from audio_utils import load_audio


class ECAPASpeakerRecognizer:
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        print(f"[*] Loading ECAPA-TDNN on {self.device}...")
        self.model = SpeakerRecognition.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir="pretrained_models/ecapa",
            run_opts={"device": self.device},
        )

    def load_audio(self, path):
        return load_audio(path, sr=16000)

    def embed(self, audio_path):
        wav = self.load_audio(audio_path)
        wav = wav.to(self.device)

        with torch.no_grad():
            emb = self.model.encode_batch(wav).squeeze(0).cpu().numpy()

        return emb

    def similarity(self, emb1, emb2):
        # Cosine similarity
        cos = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2) + 1e-9)
        return float(cos)

    def compare_with_directory(self, target_audio, candidates_dir):
        target_emb = self.embed(target_audio)

        scores = {}

        for file in sorted(os.listdir(candidates_dir)):
            if file.endswith(".wav"):
                path = os.path.join(candidates_dir, file)
                cand_emb = self.embed(path)
                sim = self.similarity(target_emb, cand_emb)

                scores[file] = sim
                print(f"Similarity(target, {file}) = {sim:.4f}")

        # Sort by similarity score (highest = best match)
        scores = dict(sorted(scores.items(), key=lambda x: x[1], reverse=True))
        return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", "-t", required=True, help="Target voice sample .wav")
    parser.add_argument("--candidates_dir", "-c", required=True, help="Folder of restored speaker audio files")
    args = parser.parse_args()

    recog = ECAPASpeakerRecognizer()
    results = recog.compare_with_directory(args.target, args.candidates_dir)

    print("\n=== Final Ranking ===")
    for k, v in results.items():
        print(f"{k}: {v:.4f}")
