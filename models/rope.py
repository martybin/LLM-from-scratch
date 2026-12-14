import torch
import torch.nn as nn


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, max_seq_len=256, base=10000.0):
        super().__init__()

        if head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError("Head dimension must be positive and even")

        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        frequencies = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        angles = torch.outer(positions, frequencies)
        self.register_buffer("cos_cached", angles.cos())
        self.register_buffer("sin_cached", angles.sin())

    def forward(self, x, offset=0):
        # x shape:
        # [Batch, Heads, Tokens, Head Dimension]
        B, H, T, D = x.shape
        if D != self.head_dim:
            raise ValueError("Invalid head dimension")

        if offset < 0 or offset + T > self.max_seq_len:
            raise ValueError("Sequence exceeds RoPE cache")

        cos = self.cos_cached[offset:offset + T].to(dtype=x.dtype)
        sin = self.sin_cached[offset:offset + T].to(dtype=x.dtype)
        cos = cos[None, None, :, :]
        sin = sin[None, None, :, :]
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        rotated_even = (x_even * cos - x_odd * sin)
        rotated_odd = (x_even * sin + x_odd * cos)
        output = torch.stack([rotated_even, rotated_odd], dim=-1).flatten(-2)

        return output
