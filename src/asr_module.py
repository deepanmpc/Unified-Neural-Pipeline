"""
ASR Module for Speech Recognition

This module provides ASR functionality using Paraformer or SenseVoice models,
with Whisper as a fallback for robustness.
"""

import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
import logging

logger = logging.getLogger(__name__)

class ASRModule:
    def __init__(self, model_name="paraformer", device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.pipeline = None
        self._load_model()

    def _load_model(self):
        try:
            if self.model_name == "paraformer":
                # Assuming Paraformer is available via FunASR or similar
                # For now, fallback to Whisper as Paraformer might require specific setup
                logger.info("Loading Paraformer model...")
                # Placeholder: integrate FunASR if available
                raise NotImplementedError("Paraformer integration pending")
            elif self.model_name == "sensevoice":
                # SenseVoice from FunASR
                logger.info("Loading SenseVoice model...")
                raise NotImplementedError("SenseVoice integration pending")
            else:
                # Fallback to Whisper
                logger.info(f"Loading Whisper model on {self.device}...")
                model_id = "openai/whisper-large-v3-turbo"
                dtype = torch.float16 if self.device == "cuda" else torch.float32
                model = AutoModelForSpeechSeq2Seq.from_pretrained(
                    model_id, torch_dtype=dtype, low_cpu_mem_usage=True, use_safetensors=True
                ).to(self.device)
                processor = AutoProcessor.from_pretrained(model_id)
                self.pipeline = pipeline(
                    "automatic-speech-recognition",
                    model=model,
                    tokenizer=processor.tokenizer,
                    feature_extractor=processor.feature_extractor,
                    torch_dtype=dtype,
                    device=0 if self.device == "cuda" else -1,
                    return_timestamps=True,
                    chunk_length_s=30,
                    batch_size=8
                )
        except Exception as e:
            logger.error(f"Failed to load ASR model: {e}")
            raise

    def transcribe(self, audio_path):
        """
        Transcribe audio file to text with timestamps and confidence.

        Args:
            audio_path (str): Path to audio file

        Returns:
            dict: {"text": str, "confidence": float, "chunks": list}
        """
        if not self.pipeline:
            raise RuntimeError("ASR pipeline not loaded")

        logger.info(f"Transcribing: {audio_path}")
        result = self.pipeline(
            audio_path,
            generate_kwargs={
                "max_new_tokens": 2048,
                "num_beams": 1,
                "do_sample": False
            }
        )

        text = result.get("text", "")
        chunks = result.get("chunks", [])

        # Calculate average confidence
        confidence = 0.0
        if chunks:
            confs = [c.get("confidence", 1.0) for c in chunks if "confidence" in c]
            if confs:
                confidence = sum(confs) / len(confs)

        return {
            "text": text,
            "confidence": confidence,
            "chunks": chunks
        }

# For backward compatibility
def transcribe(audio_path):
    asr = ASRModule()
    return asr.transcribe(audio_path)
