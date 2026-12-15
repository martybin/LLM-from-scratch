import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
import config
from tokenizer.bpe import BPETokenizer
from training.dataloader import create_dataloader
from models.embedding import TokenEmbedding
from models.attention import CausalSelfAttention

# Load tokenizer
tokenizer = BPETokenizer.load(config.TOKENIZER_PATH)
# Load training text
text = Path(config.TRAIN_PATH).read_text(encoding="utf-8")
# Create dataloader
loader = create_dataloader(
    text=text,
    tokenizer=tokenizer,
    batch_size=config.BATCH_SIZE,
    context_length=config.CONTEXT_LENGTH,
    stride=config.STRIDE
)
# Create embedding
embedding = TokenEmbedding(
    vocab_size=tokenizer.vocab_size,
    embedding_dim=config.EMBEDDING_DIM
).to(config.DEVICE)

# Create attention
attention = CausalSelfAttention(
    embedding_dim=config.EMBEDDING_DIM,
    num_heads=config.NUM_HEADS,
    context_length=config.CONTEXT_LENGTH,
    dropout=config.DROPOUT,
    use_rope=True
).to(config.DEVICE)
# Load batch
x, y = next(iter(loader))
x = x.to(config.DEVICE)
# Token embedding
embedded = embedding(x)
# Self-attention
output = attention(embedded)

print("Token IDs:", x.shape)
print("Embedding:", embedded.shape)
print("Attention:", output.shape)
# Test gradient propagation
loss = output.square().mean()
loss.backward()
assert embedding.weight.grad is not None
assert attention.qkv.weight.grad is not None

print("Gradient Flow: PASSED")
print("Pipeline Test: PASSED")
