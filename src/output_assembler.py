# src/assembler.py
import json
import os
import soundfile as sf
import numpy as np
from typing import List, Dict, Any

def stitch_segments_to_file(segments: List[Dict[str,Any]], out_path: str, sample_rate=16000):
    """
    segments: list of dicts {"audio_path":..., "start": float, "end": float, "speaker":...}
    This will concatenate the audio files (assumed mono, same sr) for the target speaker
    into out_path. Segments are appended in chronological order.
    """
    out_audio = []
    sr = sample_rate
    for seg in segments:
        data, sr_file = sf.read(seg["audio_path"])
        # if stereo -> mono
        if data.ndim > 1:
            data = data.mean(axis=1)
        out_audio.append(data)
    if len(out_audio) == 0:
        raise RuntimeError("No segments to write")
    concatenated = np.concatenate(out_audio, axis=0)
    sf.write(out_path, concatenated, sr)
    return out_path


def assemble_json(diarization_timeline: List[Dict[str, Any]],
                  asr_results: Dict[str, List[Dict[str, Any]]],
                  speaker_scores: Dict[str, float],
                  target_label: str = None,
                  out_json: str = "diarization.json"):
    """
    diarization_timeline: list of {start, end, cluster_id}
    asr_results: mapping cluster_id_or_file -> list of {start,end,text,confidence}
    speaker_scores: mapping separated_file -> similarity_to_target
    target_label: optional final label name "Target"
    """
    results = []
    # Build inverted mapping from file->speaker label if available
    # We'll assume asr_results keys include cluster ids or filenames
    for seg in diarization_timeline:
        start = seg["start"]
        end = seg["end"]
        cluster = seg.get("cluster", seg.get("speaker", "Unknown"))
        # collect ASR texts that fall inside this interval from all ASR results
        texts = []
        confs = []
        for key, chunks in asr_results.items():
            for c in chunks:
                cstart = c.get("start", None)
                cend = c.get("end", None)
                if cstart is None or cend is None:
                    continue
                # overlap check (chunk inside diarization segment)
                if not (cend < start or cstart > end):
                    texts.append(c.get("text","").strip())
                    confs.append(c.get("confidence", 0.0))
        joined = " ".join(t for t in texts if t)
        confidence = float(sum(confs)/len(confs)) if confs else 0.0
        label = cluster
        # if we have a mapping from cluster -> separated file similarity, optionally mark target
        # (This requires that cluster names can be mapped to separated file names)
        results.append({
            "speaker": label,
            "start": float(start),
            "end": float(end),
            "text": joined,
            "confidence": confidence
        })
        # Re-label the target speaker based on similarity scores
        if target_label and speaker_scores:
            best_file = max(speaker_scores.items(), key=lambda x: x[1])[0]
            best_score = speaker_scores[best_file]
            # Find segments that correspond to the best separated file
            # This is a heuristic: assume the speaker with highest average confidence in ASR results
            speaker_confidences = {}
            for r in results:
                speaker = r["speaker"]
                if speaker not in speaker_confidences:
                    speaker_confidences[speaker] = []
                speaker_confidences[speaker].append(r["confidence"])

            # Label the speaker with highest average confidence as Target if score > threshold
            if best_score > 0.5:  # similarity threshold
                target_speaker = max(speaker_confidences.items(), key=lambda x: sum(x[1])/len(x[1]) if x[1] else 0)[0]
                for r in results:
                    if r["speaker"] == target_speaker:
                        r["speaker"] = target_label

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    return out_json


# Example helper to map separated file names to diarization clusters (simple heuristic)
def map_separated_to_clusters(separated_files: List[str], diarization_timeline: List[Dict[str,Any]]):
    """
    This function is dataset-specific; a simple possibility:
    name each separated file as speaker_X and return a mapping to clusters.
    For robust matching, compare embeddings between cluster-audio and separated files.
    """
    mapping = {}
    for i, f in enumerate(separated_files, start=1):
        mapping[f] = f"speaker_{i}"
    return mapping