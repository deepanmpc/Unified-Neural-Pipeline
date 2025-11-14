# src/api_server.py
import os
import shutil
import uuid
import asyncio
import tempfile
from fastapi import FastAPI, UploadFile, File, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, FileResponse
import uvicorn
from typing import Dict, Any
from extract_speech import SpeechExtractor
from output_assembler import assemble_json, stitch_segments_to_file
from audio_index import ChromaAudioTextIndex
from recognize_speaker import ERes2NetSpeakerRecognizer
from asr_module import ASRModule
from add_punctuation import PunctuationRestorer
from detect_endpoints import EndpointDetector
from visualize import add_visualization_route

app = FastAPI(title="Target Speaker Diarization and ASR System")

# Add visualization route
add_visualization_route(app)

# instantiate DB & modules (singletons)
idx = ChromaAudioTextIndex()
speaker_recog = ERes2NetSpeakerRecognizer()
asr = ASRModule()
punct = PunctuationRestorer()
endpoint_detector = EndpointDetector()

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.post("/process_offline")
async def process_offline(mixture: UploadFile = File(...), target: UploadFile = File(...)):
    """
    Accept mixture + target, run end-to-end offline pipeline and return diarization.json
    """
    tmp = tempfile.mkdtemp(prefix="unl_")
    try:
        mix_path = os.path.join(tmp, "mixture.wav")
        targ_path = os.path.join(tmp, "target.wav")
        with open(mix_path, "wb") as f:
            f.write(await mixture.read())
        with open(targ_path, "wb") as f:
            f.write(await target.read())

        # 1. Endpoint detection
        endpoints = endpoint_detector.detect_endpoints(mix_path)

        # 2. Extract speech-only
        extractor = SpeechExtractor()
        extracted = extractor.extract_speech(mix_path, output_path=os.path.join(tmp, "extracted.wav"))

        # 3. Denoise
        from denoise_audio import AudioDenoiser
        denoiser = AudioDenoiser()
        clean = denoiser.denoise(extracted, output_path=os.path.join(tmp, "clean_speech.wav"))

        # 4. Overlap detect
        from detect_overlaps import OverlapDetector
        od = OverlapDetector()
        overlaps = od.detect_overlap(clean)

        # 5. Separation -> separated files
        from separate_speech import separate_file
        separated_dir = os.path.join(tmp, "separated")
        os.makedirs(separated_dir, exist_ok=True)
        separated = separate_file(clean, out_dir=separated_dir, n_sources=2)

        # 6. Restoration
        from restore_audio import AudioRestorer
        restorer = AudioRestorer()
        restored_files = []
        for s in separated:
            outp = s.replace(".wav", "_restored.wav")
            restorer.restore(s, outp)
            restored_files.append(outp)

        # 7. Speaker recognition
        scores = {}
        for r in restored_files:
            sim = speaker_recog.similarity(speaker_recog.embed(targ_path), speaker_recog.embed(r))
            scores[r] = sim

        # 8. ASR per restored file
        asr_results = {}
        for r in restored_files:
            res = asr.transcribe(r)
            # Punctuation restoration
            res_text = res["text"]
            punct_text = punct.restore(res_text)
            # Normalize chunks
            chunks = res.get("chunks", [])
            normalized = []
            for c in chunks:
                normalized.append({
                    "start": c.get("timestamp", (0.0,0.0))[0] if isinstance(c.get("timestamp", None), (list,tuple)) else c.get("start", 0.0),
                    "end": c.get("timestamp", (0.0,0.0))[1] if isinstance(c.get("timestamp", None), (list,tuple)) else c.get("end", 0.0),
                    "text": c.get("text", ""),
                    "confidence": c.get("confidence", 0.0)
                })
            asr_results[os.path.basename(r)] = normalized

        # 8. diarization timeline - you likely have pyannote diag result saved earlier; placeholder:
        # For a proper timeline, run pyannote diarization on mix_path and get segments.
        from pyannote.audio import Pipeline
        diar_pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization")
        diar = diar_pipeline(mix_path)
        timeline = []
        for turn, track, speaker in diar.itertracks(yield_label=True):
            timeline.append({"start": turn.start, "end": turn.end, "cluster": speaker})

        # 9. assemble final JSON
        diarf = os.path.join(tmp, "diarization.json")
        assemble_json(timeline, asr_results, scores, target_label="Target", out_json=diarf)

        # 9. target_speaker.wav - stitch segments for target speaker
        target_segments = [seg for seg in timeline if seg.get("cluster") == "Target" or "Target" in str(seg.get("cluster", ""))]
        target_out = os.path.join(tmp, "target_speaker.wav")
        if target_segments:
            # Assuming we have the original audio segments; for simplicity, copy best file
            best_file = max(scores.items(), key=lambda x: x[1])[0] if scores else None
            if best_file:
                shutil.copy(best_file, target_out)
        else:
            # Fallback: copy best scored file
            best_file = max(scores.items(), key=lambda x: x[1])[0] if scores else None
            if best_file:
                shutil.copy(best_file, target_out)

        # persist Chromadb (index ASR chunks and audio)
        # add text chunks to chroma
        all_texts = []
        metas = []
        for fname, chunks in asr_results.items():
            for c in chunks:
                all_texts.append(c["text"])
                metas.append({"file": fname, "start": c["start"], "end": c["end"]})
        idx.add_text_chunks(all_texts, metadatas=metas)
        idx.add_audio_files([targ_path] + restored_files, metadatas=[{"role":"target"}] + [{"role":"separated"} for _ in restored_files])
        idx.persist()

        # return diarization.json
        return FileResponse(diarf, media_type="application/json", filename="diarization.json")
    finally:
        # cleanup if you want; comment out if debugging
        shutil.rmtree(tmp, ignore_errors=True)


# Simple WebSocket streaming blueprint
class ConnectionManager:
    def __init__(self):
        self.active_connections: Dict[str, WebSocket] = {}

    async def connect(self, websocket: WebSocket, client_id: str):
        await websocket.accept()
        self.active_connections[client_id] = websocket

    def disconnect(self, client_id: str):
        self.active_connections.pop(client_id, None)

manager = ConnectionManager()

@app.websocket("/ws/stream/{client_id}")
async def stream_ws(websocket: WebSocket, client_id: str):
    """
    Accepts binary audio chunks (wav frames) or base64 used by client.
    This blueprint collects incoming chunks, writes to tmp file, and runs periodic VAD+ASR.
    """
    await manager.connect(websocket, client_id)
    buffer = bytearray()
    CHUNK_SIZE_SECONDS = 3.0
    try:
        while True:
            msg = await websocket.receive_bytes()
            # append bytes to buffer
            buffer.extend(msg)
            # If buffer length > threshold, flush to a tmp file and process
            # WARNING: this is simplified. In prod you need RTP, PCM format checks, etc.
            if len(buffer) > 16000 * 2 * CHUNK_SIZE_SECONDS:  # 16kHz * 2 bytes * seconds (mono 16-bit)
                fname = f"stream_{client_id}_{uuid.uuid4().hex}.wav"
                with open(fname, "wb") as f:
                    f.write(buffer)
                # Here run a small pipeline: Endpoint detection -> VAD -> ASR
                # Quick: run endpoint detection + ASR on fname and send partial transcript
                endpoints = endpoint_detector.detect_endpoints(fname)
                res = asr.transcribe(fname)
                text = res.get("text", "")
                # Punctuation
                text = punct.restore(text)
                await websocket.send_json({"partial_transcript": text})
                # clear buffer
                buffer = bytearray()
    except WebSocketDisconnect:
        manager.disconnect(client_id)
    except Exception as e:
        manager.disconnect(client_id)
        await websocket.send_json({"error": str(e)})


if __name__ == "__main__":
    uvicorn.run("api_server:app", host="0.0.0.0", port=8000, reload=False)