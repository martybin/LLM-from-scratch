import torch
from models.attention import CausalSelfAttention
from models.feed_forward import SwiGLUFeedForward
from models.normalization import RMSNorm

device = ("cuda" if torch.cuda.is_available() else "cpu")
use_bf16 = (device == "cuda" and torch.cuda.is_bf16_supported())

C = 384

attention = CausalSelfAttention(
    embedding_dim=C,
    num_heads=6,
    context_length=256,
    dropout=0.0
).to(device)
ffn = SwiGLUFeedForward(embedding_dim=C, dropout=0.0).to(device)
norm1 = RMSNorm(C).to(device)
norm2 = RMSNorm(C).to(device)
x = torch.randn(4, 256, C, device=device)
with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
    x = x + attention(norm1(x))
    x = x + ffn(norm2(x))
    loss = x.float().square().mean()

loss.backward()
assert torch.isfinite(loss)

for module in [attention, ffn, norm1, norm2]:
    for name, param in module.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name

print("Device:", device)
print("BF16 Enabled:", use_bf16)
print("Output Shape:", x.shape)
print("Output Dtype:", x.dtype)
print("Loss:", loss.item())
if device == "cuda":
    print(
        "Peak Allocated VRAM:",
        torch.cuda.max_memory_allocated() / 1024 ** 2,
        "MiB"
    )
print("Mixed Precision Test: PASSED")
