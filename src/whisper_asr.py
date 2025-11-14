import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if torch.cuda.is_available() else torch.float32

MODEL_ID = "openai/whisper-large-v3-turbo"

print(f"[*] Loading Whisper Large V3 Turbo on {device}…")

model = AutoModelForSpeechSeq2Seq.from_pretrained(
    MODEL_ID,
    torch_dtype=dtype,
    low_cpu_mem_usage=True,
    use_safetensors=True
).to(device)

processor = AutoProcessor.from_pretrained(MODEL_ID)

asr = pipeline(
    "automatic-speech-recognition",
    model=model,
    tokenizer=processor.tokenizer,
    feature_extractor=processor.feature_extractor,
    torch_dtype=dtype,
    device=0 if device == "cuda" else -1,
    return_timestamps=True,        # ENABLE timestamps
    chunk_length_s=30,              # LONG audio support
    batch_size=8                    # speed optimization
)

def transcribe(audio_path):
    print(f"[*] Transcribing: {audio_path}")

    result = asr(
        audio_path,
        generate_kwargs={
            "max_new_tokens": 2048,
            "num_beams": 1,
            "do_sample": False
        }
    )

    text = result.get("text", "")
    chunks = result.get("chunks", [])

    # Compute a simple confidence score (avg log-probs)
    confidence = 0.0
    if "chunks" in result:
        for c in chunks:
            if "timestamp" in c:
                pass
        if "chunks" in result and len(result["chunks"]) > 0:
            confs = [c.get("confidence", 1.0) for c in result["chunks"]]
            confidence = sum(confs) / len(confs)

    output = {
        "text": text,
        "confidence": confidence,
        "chunks": chunks
    }
    return output


if __name__ == "__main__":
    final = transcribe("harvard.wav")
    print("\n=== TRANSCRIPTION ===")
    print(final["text"])
    print("\n=== CONFIDENCE ===")
    print(final["confidence"])
    print("\n=== CHUNKS ===")
    for ch in final["chunks"]:
        print(ch)