class CharacterTokenizer():
    """
    This class will tokenize the characters
    """
    def __init__(self, text):
        self.char = sorted(set(text))
        self.vocab_size = len(self.char)
        self.stoi = {
            char: i for i, char in enumerate(self.char)
        }
        self.itos = {
            i: char for i, char in enumerate(self.char)
        }

    def encode(self, text):
        return [self.stoi[char] for char in text]

    def decode(self, tokens):
        return ''.join(self.itos[token] for token in tokens)  
