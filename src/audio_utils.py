import librosa
import soundfile as sf
import torch
import numpy as np

def load_audio(path, sr=16000):
    """
    Load audio file using librosa, return torch tensor (1, time)
    """
    wav, _ = librosa.load(path, sr=sr, mono=True)
    wav = torch.tensor(wav, dtype=torch.float32).unsqueeze(0)
    return wav

def save_audio(path, wav, sr):
    """
    Save torch tensor (1, time) or (time,) to audio file
    """
    if isinstance(wav, torch.Tensor):
        wav = wav.squeeze(0).numpy()
    sf.write(path, wav, sr)
