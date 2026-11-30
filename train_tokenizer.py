from pathlib import Path
from tokenizer.bpe import BPETokenizer

text = Path("data/train.txt").read_text(encoding="utf-8")
tokenizer = BPETokenizer()
tokenizer.train(text=text, vocab_size=400, verbose=True)
tokenizer.save("tokenizer/tokenizer.json")

print("\nTraining completed!")
print("Vocabulary Size:", tokenizer.vocab_size)
print("Special Tokens:", tokenizer.special_tokens)

test_text = "سلام دنیا! I love Python."
tokens = tokenizer.encode(test_text, add_bos=True, add_eos=True)
decoded = tokenizer.decode(tokens)

print("\nOriginal:", test_text)
print("Tokens:", tokens)
print("Decoded:", decoded)
print("Token Count:", len(tokens))
print("Original Byte Count:", len(test_text.encode("utf-8")))

assert decoded == test_text

print("\nRound-trip Test: PASSED")
