"""
speech_separation.py

Usage:
    python speech_separation.py --input clean_speech.wav --out_dir separated/ --n_sources 2

Produces:
    separated/speaker_1.wav
    separated/speaker_2.wav
    ...
"""

import os
import argparse
import soundfile as sf
import numpy as np
import torch

def ensure_dir(d):
    if not os.path.exists(d):
        os.makedirs(d, exist_ok=True)

# ======= Primary: MossFormer2 (recommended) =======
def mossformer_separate(waveform, sample_rate, n_sources=2, device="cpu"):
    """
    waveform: numpy array shape (samples,) or (channels, samples)
    returns: list of numpy arrays (each source waveform)
    """
    try:
        # Assuming MossFormer2 is available via Asteroid or custom implementation
        # For now, fallback to SepFormer as MossFormer2 might require specific setup
        from speechbrain.pretrained import SepformerSeparation as Sepformer
        print("[*] Loading MossFormer2 (fallback to SepFormer for now)...")
        model = Sepformer.from_hparams(
            source="speechbrain/sepformer-wham",
            savedir="pretrained_models/sepformer-wham",
            run_opts={"device": device}
        )
        model.device = torch.device(device)
    except Exception as e:
        raise RuntimeError("MossFormer2/SepFormer not available.") from e

    # SpeechBrain expects a (batch, time) torch tensor (mono)
    if waveform.ndim == 2:
        # convert to mono by averaging channels
        waveform = waveform.mean(axis=0)

    waveform_tensor = torch.tensor(waveform, dtype=torch.float32).unsqueeze(0).to(device)

    with torch.no_grad():
        estimated_sources = model.separate_batch(waveform_tensor)  # shape: (batch, n_src, samples)
        est = estimated_sources.squeeze(0).cpu().numpy()  # (n_src, samples)

    # Clip or pad to n_sources
    if est.shape[0] >= n_sources:
        return [est[i] for i in range(n_sources)]
    else:
        out = [est[i] for i in range(est.shape[0])]
        for _ in range(n_sources - est.shape[0]):
            out.append(np.zeros_like(est[0]))
        return out

# ======= Fallback: Asteroid Conv-TasNet (if sepformer load fails) =======
def conv_tasnet_separate(waveform, sample_rate, n_sources=2, device="cpu"):
    try:
        from asteroid.models import ConvTasNet
        from asteroid.data.audio import Audio
    except Exception as e:
        raise RuntimeError("Asteroid ConvTasNet fallback not available.") from e

    print("[*] Using Asteroid Conv-TasNet fallback (requires downloaded checkpoint).")
    # You need to provide or download a pretrained checkpoint path.
    # Here we will attempt to load a commonly used pretrained model via asteroid hub if available.
    # NOTE: Replace this checkpoint path with a real one if needed.
    ckpt = "https://zenodo.org/record/4730474/files/conv_tasnet_wham_sep_model.ckpt"  # example (may not exist)
    model = ConvTasNet.from_pretrained(ckpt).to(device)

    if waveform.ndim == 2:
        waveform = waveform.mean(axis=0)
    x = torch.tensor(waveform, dtype=torch.float32).unsqueeze(0).to(device)  # (1, samples)

    with torch.no_grad():
        est = model.separate(x)  # shape (batch, n_src, samples)
        est = est.squeeze(0).cpu().numpy()

    if est.shape[0] >= n_sources:
        return [est[i] for i in range(n_sources)]
    else:
        out = [est[i] for i in range(est.shape[0])]
        for _ in range(n_sources - est.shape[0]):
            out.append(np.zeros_like(est[0]))
        return out

# ======= Utility: save separated sources =======
def save_sources(sources, sample_rate, out_dir, prefix="speaker"):
    ensure_dir(out_dir)
    paths = []
    for i, src in enumerate(sources, start=1):
        # Normalize to avoid clipping
        maxv = np.max(np.abs(src)) + 1e-9
        if maxv > 1.0:
            src = src / maxv
        path = os.path.join(out_dir, f"{prefix}_{i}.wav")
        sf.write(path, src.astype(np.float32), sample_rate)
        paths.append(path)
        print(f"[+] Saved {path}")
    return paths

# ======= Main wrapper =======
def separate_file(input_path, out_dir="separated", n_sources=2, device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] Using device: {device}")

    waveform, sr = sf.read(input_path, always_2d=False)
    # waveform shape: (samples,) or (samples, channels). Convert to (channels, samples) if needed.
    if waveform.ndim == 2:
        # soundfile returns (samples, channels) -> transpose to (channels, samples)
        waveform = waveform.T

    # unify to numpy 1D mono signal for models that expect mono
    if waveform.ndim == 2:
        wav_mono = waveform.mean(axis=0)
    else:
        wav_mono = waveform

    # Try MossFormer2 first
    try:
        sources = mossformer_separate(wav_mono, sr, n_sources=n_sources, device=device)
    except Exception as e:
        print("[!] MossFormer2 failed:", str(e))
        print("[*] Trying Conv-TasNet fallback...")
        sources = conv_tasnet_separate(wav_mono, sr, n_sources=n_sources, device=device)

    paths = save_sources(sources, sr, out_dir)
    return paths

# ======= CLI =======
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", required=True, help="Path to clean speech wav (mono or stereo).")
    parser.add_argument("--out_dir", "-o", default="separated", help="Directory to save separated sources.")
    parser.add_argument("--n_sources", "-n", type=int, default=2, help="Number of sources to separate (2 default).")
    parser.add_argument("--device", "-d", default=None, help="cpu or cuda (auto-detect if not set).")
    args = parser.parse_args()

    paths = separate_file(args.input, out_dir=args.out_dir, n_sources=args.n_sources, device=args.device)
    print("\nDone. Separated files:")
    for p in paths:
        print("  -", p)