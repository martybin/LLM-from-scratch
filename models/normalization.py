import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    def __init__(self, embedding_dim, eps=1e-5):
        super().__init__()

        self.eps = eps
        self.weight = nn.Parameter(torch.ones(embedding_dim))
        self.bias = nn.Parameter(torch.zeros(embedding_dim))

    def forward(self, x):
        input_dtype = x.dtype
        x = x.float()
        mean = x.mean(dim=-1, keepdim=True)
        variance = (x - mean).pow(2).mean(dim=-1, keepdim=True)
        normalized = (x - mean) * torch.rsqrt(variance + self.eps)
        output = (normalized * self.weight.float() + self.bias.float())
        return output.to(input_dtype)


class RMSNorm(nn.Module):
    def __init__(self, embedding_dim, eps=1e-6):
        super().__init__()

        self.eps = eps
        self.weight = nn.Parameter(torch.ones(embedding_dim))

    def forward(self, x):
        input_dtype = x.dtype
        x = x.float()
        mean_square = x.pow(2).mean(dim=-1, keepdim=True)
        normalized = x * torch.rsqrt(mean_square + self.eps)
        output = (normalized * self.weight.float())
        return output.to(input_dtype)
