import torch
import numpy as np
import soundfile as sf
from audio_utils import load_audio

class SpeechExtractor:
    def __init__(self, vad_model="snakers4/silero-vad"):
        self.model, self.utils = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False
        )
        (self.get_speech_ts,
         self.save_audio,
         self.read_audio,
         self.VADIterator,
         self.collect_chunks) = self.utils

    def extract_speech(self, input_path, output_path="extracted_audio.wav"):
        wav = load_audio(input_path, sr=16000)
        wav = wav.squeeze(0).numpy()
        
        speech_timestamps = self.get_speech_ts(wav, self.model, sampling_rate=16000)

        if len(speech_timestamps) == 0:
            raise ValueError("No speech detected in the file.")

        # Collect all speech chunks
        speech_audio = self.collect_chunks(speech_timestamps, wav)

        # Save final speech-only file
        sf.write(output_path, speech_audio, 16000)
        return output_path


if __name__ == "__main__":
    extractor = SpeechExtractor()
    output = extractor.extract_speech("mixed_audio.wav")
    print("Created:", output)
