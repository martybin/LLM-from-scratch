import torch
import torch.nn as nn
from models.normalization import LayerNorm, RMSNorm

torch.manual_seed(42)

device = ("cuda" if torch.cuda.is_available() else "cpu")

B = 4
T = 16
C = 384

x = torch.randn(B, T, C, device=device) * 10 + 5
layer_norm = LayerNorm(C).to(device)
rms_norm = RMSNorm(C).to(device)
ln_output = layer_norm(x)
rms_output = rms_norm(x)
# Test 1: Shape
assert ln_output.shape == x.shape
assert rms_output.shape == x.shape
# Test 2: LayerNorm mean and variance
mean = ln_output.mean(dim=-1)
variance = ln_output.var(dim=-1, unbiased=False)
assert torch.allclose(mean, torch.zeros_like(mean), atol=1e-5)
assert torch.allclose(variance, torch.ones_like(variance), atol=1e-5)
# Test 3: RMSNorm output RMS
rms = rms_output.square().mean(dim=-1).sqrt()
assert torch.allclose(rms,torch.ones_like(rms), atol=1e-5)
# Test 4: Compare with native PyTorch
reference_ln = nn.LayerNorm(C, eps=1e-5).to(device)
reference_rms = nn.RMSNorm(C, eps=1e-6).to(device)
assert torch.allclose(ln_output, reference_ln(x), atol=1e-5, rtol=1e-5)
assert torch.allclose(rms_output, reference_rms(x), atol=1e-5, rtol=1e-5)
# Test 5: Zero input stability
zeros = torch.zeros_like(x)
assert torch.isfinite(layer_norm(zeros)).all()
assert torch.isfinite(rms_norm(zeros)).all()
# Test 6: Gradient flow
loss = rms_output.square().mean()
loss.backward()
assert rms_norm.weight.grad is not None
assert torch.isfinite(rms_norm.weight.grad).all()

print("Shape Test: PASSED")
print("LayerNorm Test: PASSED")
print("RMSNorm Test: PASSED")
print("PyTorch Comparison: PASSED")
print("Numerical Stability: PASSED")
print("Gradient Test: PASSED")

print("All Normalization Tests: PASSED")
