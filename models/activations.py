import math
import torch
import torch.nn as nn


class ReLU(nn.Module):
    def forward(self, x):
        return torch.clamp(x, min=0)

class GELU(nn.Module):
    def forward(self, x):
        return 0.5 * x * (
            1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x.pow(3)))
        )

class SiLU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)
