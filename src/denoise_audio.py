import librosa
import soundfile as sf
import numpy as np
import torch
from audio_utils import load_audio, save_audio

class AudioDenoiser:
    def __init__(self, model_name="demucs_hybrid_v4"):
        self.model_name = model_name

        # Make sure the model is downloaded
        self.model = torch.hub.load(
            repo_or_dir="facebookresearch/demucs",
            model=self.model_name,
            source="github",
            trust_repo=True
        )

    def denoise(self, input_path, output_path="clean_speech.wav"):
        """
        Denoise speech using Demucs Hybrid v4 model.
        """
        print(f"[*] Loading {self.model_name} for denoising...")

        wav = load_audio(input_path, sr=16000)
        wav = wav.unsqueeze(0)  # Add batch dimension

        with torch.no_grad():
            enhanced = self.model(wav)[0]

        save_audio(output_path, enhanced.cpu(), 16000)

        print(f"[+] Denoised audio saved as {output_path}")
        return output_path


if __name__ == "__main__":
    denoiser = AudioDenoiser()
    denoised_file = denoiser.denoise("extracted_audio.wav")
    print("Created:", denoised_file)
