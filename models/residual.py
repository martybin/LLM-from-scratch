import torch.nn as nn

class ResidualConnection(nn.Module):
    def __init__(self, module, dropout=0.0):
        super().__init__()

        self.module = module
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        output = self.module(x)
        if output.shape != x.shape:
            raise ValueError("Residual shape mismatch")

        return x + self.dropout(output)
