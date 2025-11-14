import webrtcvad
import soundfile as sf
import numpy as np
import scipy.signal
from audio_utils import load_audio

class EndpointDetector:
    def __init__(self, aggressiveness=2, sample_rate=16000, frame_duration=30):
        self.vad = webrtcvad.Vad(aggressiveness)
        self.sample_rate = sample_rate
        self.frame_duration = frame_duration
        self.frame_length = int(sample_rate * frame_duration / 1000)

    def detect_endpoints(self, audio_path):
        """
        Detect speech endpoints using WebRTC VAD.
        Returns list of (start_time, end_time) tuples in seconds.
        """
        wav = load_audio(audio_path, sr=self.sample_rate)
        wav = wav.squeeze(0).numpy()
        
        # Convert to 16-bit PCM
        wav = (wav * 32767).astype(np.int16)
        
        # Process in frames
        frames = []
        for i in range(0, len(wav), self.frame_length):
            frame = wav[i:i+self.frame_length]
            if len(frame) == self.frame_length:
                frames.append(frame.tobytes())
        
        # Run VAD
        speech_frames = []
        for i, frame in enumerate(frames):
            if self.vad.is_speech(frame, self.sample_rate):
                speech_frames.append(i)
        
        # Group consecutive speech frames into segments
        if not speech_frames:
            return []
        
        segments = []
        start = speech_frames[0]
        prev = speech_frames[0]
        
        for frame_idx in speech_frames[1:]:
            if frame_idx != prev + 1:
                # End of segment
                start_time = start * self.frame_length / self.sample_rate
                end_time = (prev + 1) * self.frame_length / self.sample_rate
                segments.append((start_time, end_time))
                start = frame_idx
            prev = frame_idx
        
        # Last segment
        start_time = start * self.frame_length / self.sample_rate
        end_time = (prev + 1) * self.frame_length / self.sample_rate
        segments.append((start_time, end_time))
        
        return segments


if __name__ == "__main__":
    detector = EndpointDetector()
    endpoints = detector.detect_endpoints("mixture_audio.wav")
    print(f"Detected {len(endpoints)} speech segments:")
    for start, end in endpoints:
        print(f"  {start:.2f}s - {end:.2f}s")
