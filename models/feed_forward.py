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
