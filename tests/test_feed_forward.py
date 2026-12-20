import torch
from models.feed_forward import FeedForward, SwiGLUFeedForward

torch.manual_seed(42)
device = ("cuda" if torch.cuda.is_available() else "cpu")

B = 4
T = 16
C = 384

x = torch.randn(B, T, C, device=device)
ffn = FeedForward(embedding_dim=C).to(device)
swiglu = SwiGLUFeedForward(embedding_dim=C).to(device)
ffn_output = ffn(x)
swiglu_output = swiglu(x)

print("Device:", device)
print("Input:", x.shape)
print("FFN Output:", ffn_output.shape)
print("SwiGLU Output:", swiglu_output.shape)

assert ffn_output.shape == x.shape
assert swiglu_output.shape == x.shape

ffn_params = sum(p.numel()for p in ffn.parameters())

swiglu_params = sum(p.numel()for p in swiglu.parameters())
print("FFN Parameters:", ffn_params)
print("SwiGLU Parameters:", swiglu_params)
# Gradient flow test
loss = swiglu_output.square().mean()
loss.backward()
for name, param in swiglu.named_parameters():
    assert param.grad is not None, name
    assert torch.isfinite(param.grad).all(), name
# Token independence test
swiglu.eval()
x_modified = x.clone()
x_modified[:, 8:, :] += 10.0
with torch.no_grad():
    original = swiglu(x)
    modified = swiglu(x_modified)

assert torch.allclose(
    original[:, :8, :],
    modified[:, :8, :],
    atol=1e-5,
    rtol=1e-5
)
print("Shape Test: PASSED")
print("Gradient Test: PASSED")
print("Token Independence Test: PASSED")
print("All FFN Tests: PASSED")
