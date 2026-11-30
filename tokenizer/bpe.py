import json

def get_stats(ids):
    counts = {}
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1

    return counts

def merge(ids, pair, new_id):
    new_ids = []
    i = 0
    while i < len(ids):
        if (i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]):
            new_ids.append(new_id)
            i += 2

        else:
            new_ids.append(ids[i])
            i += 1
    return new_ids


class BPETokenizer:
    """
    A BPE (Byte Pair Encoding) tokenizer.
    """
    SPECIAL_TOKENS = [
        "<BOS>",
        "<EOS>",
        "<PAD>",
        "<USER>",
        "<ASSISTANT>",
        "<SYSTEM>",
        "<IMAGE>",
        "<AUDIO>",
        "<VIDEO>"
    ]
    
    def __init__(self):
        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.special_tokens = {}
        self._register_special_tokens()

    def _register_special_tokens(self):
        start_id = len(self.vocab)
        self.special_tokens = {
            token: start_id + i
            for i, token in enumerate(
                self.SPECIAL_TOKENS
            )
        }

    @property
    def vocab_size(self):
        return (
            len(self.vocab)
            + len(self.special_tokens)
        )

    def train(self, text, vocab_size, verbose=True):
        min_vocab_size = (
            256 + len(self.SPECIAL_TOKENS)
        )
        if vocab_size < min_vocab_size:
            raise ValueError(
                f"Vocabulary must be >= "
                f"{min_vocab_size}"
            )
        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}
        ids = list(text.encode("utf-8"))
        num_merges = vocab_size - min_vocab_size
        for i in range(num_merges):
            stats = get_stats(ids)
            if not stats:
                break

            pair = max(stats, key=stats.get)
            new_id = 256 + i
            ids = merge(ids, pair, new_id)
            self.merges[pair] = new_id
            self.vocab[new_id] = (self.vocab[pair[0]] + self.vocab[pair[1]])
            if verbose:
                print(
                    f"Merge {i + 1}/{num_merges} | "
                    f"Pair: {pair} | "
                    f"ID: {new_id} | "
                    f"Frequency: {stats[pair]}"
                )
        self._register_special_tokens()

    def encode(self, text, add_bos=False, add_eos=False):
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            stats = get_stats(ids)
            pair = min(stats, key=lambda p: self.merges.get(p,float("inf")))
            if pair not in self.merges:
                break

            new_id = self.merges[pair]
            ids = merge(ids, pair, new_id)
        if add_bos:
            ids.insert(0, self.special_tokens["<BOS>"])

        if add_eos:
            ids.append(self.special_tokens["<EOS>"])

        return ids

    def decode(self, ids, skip_special=True):
        inverse_special = {v: k for k, v in self.special_tokens.items()}
        parts = []
        for token_id in ids:
            if token_id in inverse_special:
                if not skip_special:
                    parts.append(inverse_special[token_id].encode("utf-8"))

                continue

            parts.append(self.vocab[token_id])

        text_bytes = b"".join(parts)

        return text_bytes.decode("utf-8", errors="replace")

    def save(self, path):
        data = {
            "merges": [[pair[0], pair[1], new_id]  for pair, new_id in self.merges.items()],
            "special_tokens": self.special_tokens
        }
        with open(path, "w", encoding="utf-8") as file:

            json.dump(data, file, ensure_ascii=False, indent=4)

    @classmethod
    def load(cls, path):
        tokenizer = cls()
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)

        for a, b, new_id in data["merges"]:
            tokenizer.merges[(a, b)] = new_id
            tokenizer.vocab[new_id] = (tokenizer.vocab[a] + tokenizer.vocab[b])

        tokenizer.special_tokens = (data["special_tokens"])
        return tokenizer
