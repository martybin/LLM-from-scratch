text = "سلام دنیا 🌍"

encoded = text.encode("utf-8")

tokens = list(encoded)

decoded = bytes(tokens).decode("utf-8")

print("Original:", text)
print("Bytes:", encoded)
print("Tokens:", tokens)
print("Character count:", len(text))
print("Byte count:", len(tokens))
print("Decoded:", decoded)

assert text == decoded
