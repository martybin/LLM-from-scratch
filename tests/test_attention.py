import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from models.attention import CausalSelfAttention

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"

B = 4
T = 16
C = 384
H = 6

attention = CausalSelfAttention(
    embedding_dim=C,
    num_heads=H,
    context_length=256,
    dropout=0.1,
    use_rope=True
).to(device)

attention.eval()
x = torch.randn(B, T, C, device=device)
output, weights = attention(x, return_weights=True)

print("=" * 50)

print("Device:", device)
print("Input:", x.shape)
print("Output:", output.shape)
print("Weights:", weights.shape)
# Test 1: Output shape
assert output.shape == (B, T, C)
assert weights.shape == (B, H, T, T)

print("\nShape Test: PASSED")
# Test 2: Attention normalization
row_sums = weights.sum(dim=-1)
assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)

print("Softmax Test: PASSED")
# Test 3: Future tokens must be masked
future_mask = torch.triu(torch.ones(T, T, device=device, dtype=torch.bool), diagonal=1)
future_weights = weights[..., future_mask]
assert torch.all(future_weights == 0)

print("Causal Mask Test: PASSED")
# Test 4: Future tokens must not affect past tokens
x_modified = x.clone()
x_modified[:, 8:, :] = torch.randn_like(x_modified[:, 8:, :])
with torch.no_grad():
    output_original = attention(x)
    output_modified = attention(x_modified)

assert torch.allclose(output_original[:, :8, :], output_modified[:, :8, :], atol=1e-5, rtol=1e-5)

print("Future Token Leakage Test: PASSED")
# Test 5: Gradient flow
attention.train()
attention.zero_grad(set_to_none=True)
output = attention(x)
loss = output.square().mean()
loss.backward()
for name, parameter in attention.named_parameters():
    assert parameter.grad is not None, name
    assert torch.isfinite(parameter.grad).all(), name

print("Gradient Flow Test: PASSED")
# Test 6: Parameter count
parameters = sum(p.numel() for p in attention.parameters())
assert parameters == 4 * C * C

print("\nParameters:", parameters)
print("\nAll Attention Tests: PASSED")
print("=" * 50)
