import sys
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tokenizer.bpe import BPETokenizer

tokenizer = BPETokenizer.load("tokenizer/tokenizer.json")
while True:
    text = input("\nEnter text: ")
    if text == "exit":
        break

    tokens = tokenizer.encode(text)
    decoded = tokenizer.decode(tokens)

    print("Tokens:", tokens)
    print("Token Count:", len(tokens))
    print("Decoded:", decoded)

    original_bytes = len(text.encode("utf-8"))
    if tokens:
        ratio = original_bytes / len(tokens)
        print("Compression Ratio:", round(ratio, 2))

    assert decoded == text