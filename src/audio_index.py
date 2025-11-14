# src/chroma_index.py
from sentence_transformers import SentenceTransformer
import numpy as np
import chromadb
from chromadb.config import Settings
import os
import uuid
from typing import List, Dict
import torch
import torchaudio
from speechbrain.pretrained import SpeakerRecognition

# Initialize clients (local)
client = chromadb.Client(Settings(chroma_db_impl="duckdb+parquet", persist_directory=".chromadb"))

class ChromaAudioTextIndex:
    def __init__(self, persist_dir=".chromadb"):
        self.client = client
        self.text_col = None
        self.audio_col = None
        self._ensure_collections()
        # text embedder
        self.text_model = SentenceTransformer("all-MiniLM-L6-v2")  # small+fast
        # audio embedder (ECAPA-TDNN)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.audio_model = SpeakerRecognition.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir="pretrained_models/ecapa",
            run_opts={"device": self.device}
        )

    def _ensure_collections(self):
        try:
            self.text_col = self.client.get_collection("text_chunks")
        except Exception:
            self.text_col = self.client.create_collection("text_chunks", metadata={"type":"text"})
        try:
            self.audio_col = self.client.get_collection("audio_embeddings")
        except Exception:
            self.audio_col = self.client.create_collection("audio_embeddings", metadata={"type":"audio"})

    def add_text_chunks(self, texts: List[str], metadatas: List[Dict]=None):
        """
        Add text chunks and precompute embeddings
        """
        ids = [str(uuid.uuid4()) for _ in texts]
        embeddings = self.text_model.encode(texts, show_progress_bar=False)
        self.text_col.add(ids=ids, documents=texts, embeddings=embeddings.tolist(), metadatas=metadatas or [{} for _ in texts])
        return ids

    def add_audio_files(self, paths: List[str], metadatas: List[Dict]=None):
        ids = []
        embs = []
        for p in paths:
            ids.append(str(uuid.uuid4()))
            emb = self._embed_audio_file(p)
            embs.append(emb.tolist())
        self.audio_col.add(ids=ids, documents=[os.path.basename(p) for p in paths],
                           embeddings=embs, metadatas=metadatas or [{} for _ in paths])
        return ids

    def _embed_audio_file(self, path):
        wav, sr = torchaudio.load(path)
        wav = wav.mean(dim=0)
        wav = wav.unsqueeze(0).to(self.device)
        with torch.no_grad():
            emb = self.audio_model.encode_batch(wav).squeeze(0).cpu().numpy()
        return emb

    def query_text(self, query: str, k=5):
        q_emb = self.text_model.encode([query])[0]
        res = self.text_col.query(query_embeddings=[q_emb.tolist()], n_results=k)
        return res

    def query_audio(self, audio_path: str, k=5):
        emb = self._embed_audio_file(audio_path).tolist()
        res = self.audio_col.query(query_embeddings=[emb], n_results=k)
        return res

    def persist(self):
        self.client.persist()

# Example usage:
# idx = ChromaAudioTextIndex()
# idx.add_text_chunks(["hello world"], [{"start":0,"end":1}])
# idx.add_audio_files(["speaker_1_restored.wav"])
# print(idx.query_text("hello"))
# print(idx.query_audio("target_sample.wav"))