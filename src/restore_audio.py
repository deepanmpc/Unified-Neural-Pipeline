"""
audio_restoration.py

Usage:
    python audio_restoration.py --input speaker_1.wav --output speaker_1_restored.wav
"""

import torch
import soundfile as sf
import torch.nn.functional as F
import argparse
import numpy as np
from audio_utils import load_audio, save_audio

class AudioRestorer:
    def __init__(self, target_db=-14.0):
        self.target_db = target_db

    def loudness_normalize(self, wav):
        rms = torch.sqrt(torch.mean(wav**2) + 1e-9)
        scalar = 10 ** (self.target_db / 20) / (rms + 1e-9)
        return wav * scalar

    def noise_reduction(self, wav, sr):
        # Skip noise reduction for very short segments
        if len(wav) < 1024:
            print(f"[!] Skipping noise reduction for short segment ({len(wav)} samples)")
            return wav
            
        # Light noise suppression using spectral gating
        window = torch.hann_window(1024)
        spec = torch.stft(wav, n_fft=1024, hop_length=256, window=window, return_complex=True)
        mag = torch.abs(spec)
        phase = torch.angle(spec)

        # Estimate noise floor (minimum magnitude over time)
        noise_floor = torch.quantile(mag, 0.1, dim=-1, keepdim=True)

        # Reduce noise by thresholding
        mask = mag > noise_floor * 1.2
        cleaned_mag = mag * mask

        # Reconstruct signal
        cleaned_spec = cleaned_mag * torch.exp(1j * phase)
        restored = torch.istft(cleaned_spec, n_fft=1024, hop_length=256, window=window)
        return restored

    def declip(self, wav):
        # Prevent unnatural peaks
        return torch.clamp(wav, -0.98, 0.98)

    def restore(self, input_path, output_path):
        wav = load_audio(input_path, sr=16000)
        wav = wav.squeeze(0)  # remove batch dim

        print(f"[*] Restoring: {input_path}")

        # Step 1: De-clip harsh peaks
        wav = self.declip(wav)

        # Step 2: Noise reduction
        wav = self.noise_reduction(wav, 16000)

        # Step 3: Loudness normalization
        wav = self.loudness_normalize(wav)

        # Final clamp to prevent digital clipping
        wav = torch.clamp(wav, -1.0, 1.0)

        save_audio(output_path, wav, 16000)
        print(f"[+] Restored audio saved as {output_path}")

        return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", required=True)
    parser.add_argument("--output", "-o", required=True)
    args = parser.parse_args()

    restorer = AudioRestorer()
    restorer.restore(args.input, args.output)
