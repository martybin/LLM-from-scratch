import torch
from models.attention import CausalSelfAttention
from models.feed_forward import SwiGLUFeedForward
from models.normalization import RMSNorm

torch.manual_seed(42)

device = ("cuda" if torch.cuda.is_available() else "cpu")

B = 4
T = 16
C = 384
H = 6

x = torch.randn(B, T, C, device=device)
norm1 = RMSNorm(C).to(device)
norm2 = RMSNorm(C).to(device)
attention = CausalSelfAttention(
    embedding_dim=C,
    num_heads=H,
    context_length=256,
    dropout=0.1,
    use_rope=True
).to(device)
ffn = SwiGLUFeedForward(embedding_dim=C, dropout=0.1).to(device)
print("Input:", x.shape)
# Attention sublayer
normalized_x = norm1(x)
attention_output = attention(normalized_x)
x = x + attention_output
print("After Attention:", x.shape)
# Feed Forward sublayer
normalized_x = norm2(x)
ffn_output = ffn(normalized_x)
x = x + ffn_output
print("After Feed Forward:", x.shape)
print("Final Output:", x.shape)
assert x.shape == (B, T, C)
assert torch.isfinite(x).all()
# Backpropagation
loss = x.square().mean()
loss.backward()
for module in [norm1, attention, norm2, ffn]:
    for name, parameter in module.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name

print("Gradient Flow: PASSED")
print("Components Integration: PASSED")
