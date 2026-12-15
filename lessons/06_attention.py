import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from models.attention import AttentionHead

device = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.randn(4, 16, 384, device=device)
head = AttentionHead(
    embedding_dim=384,
    head_dim=64,
    context_length=16
).to(device)
output = head(x)

print("Input:", x.shape)
print("Output:", output.shape)
print("Device:", output.device)

assert output.shape == (4, 16, 64)

print("Single Head Test: PASSED")