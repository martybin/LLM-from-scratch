import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.rope import RotaryEmbedding


class AttentionHead(nn.Module):
    def __init__(self, embedding_dim, head_dim, context_length, dropout=0.1):
        super().__init__()

        self.head_dim = head_dim
        self.query = nn.Linear(embedding_dim, head_dim, bias=False)
        self.key = nn.Linear(embedding_dim, head_dim, bias=False)
        self.value = nn.Linear(embedding_dim, head_dim, bias=False)
        self.register_buffer(
            name="mask",
            tensor=torch.tril(torch.ones(context_length, context_length, dtype=torch.bool)),
            persistent=False
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        if T > self.mask.size(0):
            raise ValueError("Context length exceeded")

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        # Attention scores
        scores = q @ k.transpose(-2, -1)
        # Scaling
        scores = scores / math.sqrt(self.head_dim)
        # Causal masking
        scores = scores.masked_fill(~self.mask[:T, :T], float("-inf"))
        # Attention weights
        weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(v.dtype)
        weights = self.dropout(weights)
        # Weighted sum of values
        output = weights @ v

        return output

class MultiHeadAttention(nn.Module):
    def __init__(self, embedding_dim, num_heads, context_length, dropout=0.1):
        super().__init__()

        if embedding_dim % num_heads != 0:
            raise ValueError("Embedding dimension must be divisible by number of heads")

        head_dim = embedding_dim // num_heads
        self.heads = nn.ModuleList([
            AttentionHead(embedding_dim=embedding_dim, head_dim=head_dim, context_length=context_length, dropout=dropout)
            for _ in range(num_heads)
        ])
        self.projection = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        outputs = [head(x) for head in self.heads]
        output = torch.cat(outputs, dim=-1)
        output = self.projection(output)
        output = self.dropout(output)

        return output

class CausalSelfAttention(nn.Module):
    def __init__(self, embedding_dim, num_heads, context_length, dropout=0.1, use_rope=True):
        super().__init__()

        if embedding_dim <= 0 or num_heads <= 0:
            raise ValueError("Invalid attention dimensions")

        if embedding_dim % num_heads != 0:
            raise ValueError("Embedding dimension must be divisible by num_heads")

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        self.context_length = context_length
        # Combined Query, Key and Value projection
        self.qkv = nn.Linear(embedding_dim, 3 * embedding_dim, bias=False)
        # Final output projection
        self.projection = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.attention_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)
        self.rope = (RotaryEmbedding(head_dim=self.head_dim,max_seq_len=context_length) if use_rope else None)
        # Causal attention mask
        mask = torch.tril(torch.ones(context_length, context_length, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x, return_weights=False):
        B, T, C = x.shape
        if T > self.context_length:
            raise ValueError("Context length exceeded")

        if C != self.embedding_dim:
            raise ValueError("Invalid embedding dimension")
        # Step 1: Create Q, K, V
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        # Step 2: Split into attention heads
        q = q.reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        # Step 3: Apply RoPE
        if self.rope is not None:
            q = self.rope(q)
            k = self.rope(k)
        # Step 4: Calculate attention scores
        scores = q @ k.transpose(-2, -1)
        # Step 5: Scale scores
        scores = scores / math.sqrt(self.head_dim)
        # Step 6: Apply causal mask
        mask = self.causal_mask[:T, :T]
        scores = scores.masked_fill(~mask, float("-inf"))
        # Step 7: Calculate attention weights
        weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(v.dtype)
        dropped_weights = self.attention_dropout(weights)
        # Step 8: Weighted sum of values
        output = dropped_weights @ v
        # Step 9: Merge all heads
        output = output.transpose(1, 2).contiguous().view(B, T, C)
        # Step 10: Final projection
        output = self.projection(output)
        output = self.output_dropout(output)
        if return_weights:
            return output, weights

        return output
