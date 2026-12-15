import torch
import matplotlib.pyplot as plt
from models.attention import CausalSelfAttention

torch.manual_seed(42)
attention = CausalSelfAttention(embedding_dim=384, num_heads=6, context_length=16, dropout=0.0)
attention.eval()
x = torch.randn(1, 16, 384)
with torch.no_grad():
    output, weights = attention(x, return_weights=True)
# Select the first batch and first head
matrix = weights[0, 0].cpu().numpy()
plt.figure(figsize=(9, 7))
plt.imshow(matrix, cmap="viridis")
plt.colorbar(label="Attention Weight")
plt.xlabel("Key Position")
plt.ylabel("Query Position")
plt.title("Causal Self-Attention - Head 1")
plt.xticks(range(16))
plt.yticks(range(16))
plt.tight_layout()
plt.savefig("attention_heatmap.png", dpi=200)
plt.show()
