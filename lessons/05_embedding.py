import torch
from models.embedding import TokenEmbedding

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"

embedding = TokenEmbedding(vocab_size=10, embedding_dim=4).to(device)
tokens = torch.tensor([
    [1, 3, 5],
    [2, 4, 6]
], dtype=torch.long, device=device)
output = embedding(tokens)

print("Token IDs:")
print(tokens)
print("\nEmbedding Weights:")
print(embedding.weight)
print("\nOutput:")
print(output)
print("\nInput Shape:", tokens.shape)
print("Weight Shape:", embedding.weight.shape)
print("Output Shape:", output.shape)
print("\nDevice:", output.device)
print(
    "Parameters:",
    sum(p.numel() for p in embedding.parameters())
)

assert output.shape == (2, 3, 4)
assert torch.equal(output[0, 0], embedding.weight[1])

optimizer = torch.optim.SGD(embedding.parameters(), lr=0.1)
before = embedding.weight.detach().clone()
optimizer.zero_grad()
output = embedding(tokens)
loss = output.sum()
loss.backward()

print("\nEmbedding Gradients:")
print(embedding.weight.grad)

optimizer.step()
after = embedding.weight.detach()
changed = (before != after).any(dim=1)

print("\nUpdated Token IDs:")
print(torch.where(changed)[0].tolist())