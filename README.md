# Target Speaker Diarization and ASR System

A modular, end-to-end system for isolating target speakers from multi-speaker conversations, performing speaker diarization, automatic speech recognition (ASR), and punctuation restoration. Supports both offline batch processing and real-time streaming.

## Features

- **Target Speaker Isolation**: Separate a specific speaker's voice using a short reference clip
- **Speaker Diarization**: Identify and timestamp speaker turns
- **ASR with Punctuation**: Transcribe speech with automatic punctuation and casing
- **Real-time Streaming**: WebSocket support for live audio processing
- **Visualization**: Web-based timeline view of speaker turns and transcripts
- **Modular Architecture**: Easily extensible with SOTA models

## Architecture

The system uses a pipeline of open-source models:

1. **Endpoint Detection**: CAM++ for speech boundary detection
2. **Voice Activity Detection**: Silero VAD for segmenting active speech
3. **Audio Denoising**: Demucs Hybrid v4 for noise and reverberation removal
4. **Overlap Detection**: PyAnnote for handling simultaneous speakers
5. **Speech Separation**: MossFormer2 (with SepFormer fallback) for isolating voices
6. **Audio Restoration**: Custom Apollo-based restoration
7. **Speaker Recognition**: ERes2NetV2-Large (with ECAPA-TDNN fallback) for target matching
8. **ASR**: Paraformer/SenseVoice (with Whisper fallback) for transcription
9. **Punctuation Restoration**: CT-Transformer (Silero) for punctuation and casing

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd target-speaker-diarization
   ```

2. Install system dependencies:
   ```bash
   # On Ubuntu/Debian
   sudo apt-get install ffmpeg

   # On macOS
   brew install ffmpeg
   ```

3. Install Python dependencies:
   ```bash
   pip install -r requirement.txt
   ```

4. Download required models (automatic on first run)

## Usage

### Offline Processing

Run the complete pipeline on audio files:

```bash
python src/run_pipeline.py --mixture mixture_audio.wav --target target_sample.wav
```

Or use the REST API:

```bash
curl -X POST "http://localhost:8000/process_offline" \
  -F "mixture=@mixture_audio.wav" \
  -F "target=@target_sample.wav" \
  --output diarization.json
```

### Real-time Streaming

Connect via WebSocket for live processing:

```javascript
const ws = new WebSocket('ws://localhost:8000/ws/stream/client123');
ws.onmessage = (event) => {
  const data = JSON.parse(event.data);
  console.log('Partial transcript:', data.partial_transcript);
};
```

### Visualization

View the timeline and transcripts in a web browser:

```
http://localhost:8000/visualize?diarization_file=path/to/diarization.json
```

## API Endpoints

- `POST /process_offline`: Process audio files offline
  - Input: `mixture` (wav), `target` (wav)
  - Output: `diarization.json`

- `WebSocket /ws/stream/{client_id}`: Real-time streaming
  - Input: Binary audio chunks
  - Output: Partial transcripts

- `GET /visualize`: Timeline visualization
  - Query: `diarization_file` path

## Output Format

The system produces a JSON file with the following structure:

```json
[
  {
    "speaker": "Target",
    "start": 0.45,
    "end": 5.62,
    "text": "Hello, how are you?",
    "confidence": 0.97
  },
  {
    "speaker": "Speaker_B",
    "start": 5.63,
    "end": 10.25,
    "text": "I'm doing well, thank you.",
    "confidence": 0.95
  }
]
```

Additionally, `target_speaker.wav` contains the isolated target speaker audio.

## Configuration

Models and parameters can be configured in the respective module files:

- `src/asr_module.py`: Choose ASR model (paraformer, sensevoice, whisper)
- `src/speech_separation.py`: Configure separation parameters
- `src/speaker_recognition.py`: Select speaker recognition model

## Development

The system is designed with modularity in mind. Each stage is implemented as a separate class:

- Add new models by extending existing classes
- Implement custom preprocessing in the pipeline
- Extend the API with additional endpoints

## Requirements

- Python 3.8+
- PyTorch
- FastAPI
- Uvicorn
- FFmpeg

See `requirement.txt` for full dependencies.

## License

[Add license information]

## Contributing

[Add contribution guidelines]
