import torch
import torch.nn as nn


class LearnedPositionalEmbedding(nn.Module):
    def __init__(self, max_seq_len, embedding_dim):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.weight = nn.Parameter(torch.empty(max_seq_len, embedding_dim))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, x):
        B, T, C = x.shape
        if T > self.max_seq_len:
            raise ValueError("Sequence exceeds maximum length")
        positions = torch.arange(T, device=x.device)
        position_embeddings = self.weight[positions]
        return x + position_embeddings


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, max_seq_len, embedding_dim):
        super().__init__()
        if embedding_dim % 2 != 0:
            raise ValueError("Embedding dimension must be even")

        position = torch.arange(max_seq_len, dtype=torch.float32).unsqueeze(1)
        frequencies = 1.0 / (10000 ** (torch.arange(0, embedding_dim, 2, dtype=torch.float32) / embedding_dim))
        angles = position * frequencies
        pe = torch.zeros(max_seq_len, embedding_dim)
        pe[:, 0::2] = torch.sin(angles)
        pe[:, 1::2] = torch.cos(angles)
        self.register_buffer("pe", pe)

    def forward(self, x):
        B, T, C = x.shape
        if T > self.pe.size(0):
            raise ValueError("Sequence exceeds maximum length")

        return x + self.pe[:T].to(dtype=x.dtype)
