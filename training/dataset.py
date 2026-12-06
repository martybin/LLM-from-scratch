import torch
from torch.utils.data import Dataset


class LLMTrainingDataset(Dataset):
    def __init__(self, text, tokenizer, context_length=256, stride=1):
        if context_length <= 0:
            raise ValueError("Context length must be positive")

        if stride <= 0:
            raise ValueError("Stride must be positive")

        self.context_length = context_length
        self.stride = stride
        token_ids = tokenizer.encode(text, add_bos=True, add_eos=True)
        self.tokens = torch.tensor(token_ids, dtype=torch.long)

    def __len__(self):
        return max(0, (len(self.tokens) - self.context_length - 1) // self.stride + 1)

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError("Invalid sample index")

        start = index * self.stride
        end = start + self.context_length
        x = self.tokens[start:end]
        y = self.tokens[start + 1:end + 1]
        return x, y
