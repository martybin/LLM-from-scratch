import torch
import torch.nn as nn
from models.activations import GELU, SiLU


class FeedForward(nn.Module):
    def __init__(self, embedding_dim, hidden_dim=None, dropout=0.1):
        super().__init__()

        if hidden_dim is None:
            hidden_dim = 4 * embedding_dim

        self.up_projection = nn.Linear(embedding_dim, hidden_dim)
        self.activation = GELU()
        self.down_projection = nn.Linear(hidden_dim, embedding_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.up_projection(x)
        x = self.activation(x)
        x = self.down_projection(x)
        x = self.dropout(x)
        return x

class SwiGLUFeedForward(nn.Module):
    def __init__(self, embedding_dim, hidden_dim=None, multiple_of=64, dropout=0.1):
        super().__init__()

        if hidden_dim is None:
            hidden_dim = int(8 * embedding_dim / 3)
            hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)

        self.hidden_dim = hidden_dim
        self.gate_projection = nn.Linear(embedding_dim, hidden_dim, bias=False)
        self.up_projection = nn.Linear(embedding_dim, hidden_dim, bias=False)
        self.down_projection = nn.Linear(hidden_dim, embedding_dim, bias=False )
        self.activation = SiLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        gate = self.activation(self.gate_projection(x))
        up = self.up_projection(x)
        hidden = gate * up
        output = self.down_projection(hidden)
        return self.dropout(output)
