"""
punctuation_restoration.py

Usage:
    python punctuation_restoration.py --input_file raw.txt
"""

import torch
import argparse
from transformers import pipeline

class PunctuationRestorer:
    def __init__(self):
        print("[*] Loading Punctuation Restoration Model...")
        # Use a simple punctuation model from transformers
        self.model = pipeline("text2text-generation", model="flexudy/t5-small-punctuation-capitalization")

    def restore(self, text: str):
        # Use the model to add punctuation
        result = self.model(text)
        return result[0]['generated_text']

    def restore_from_file(self, path):
        with open(path, "r") as f:
            raw = f.read().strip()
        restored = self.restore(raw)
        return restored


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", "-i", required=True)
    args = parser.parse_args()

    restorer = PunctuationRestorer()
    restored = restorer.restore_from_file(args.input_file)

    print("\n=== PUNCTUATED TEXT ===\n")
    print(restored)
