import torch
import torch.nn.functional as F
from tokenizer.character import CharacterTokenizer
from models.bigram import BigramLanguageModel

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
# 1. Training data
text = """
سلام دنیا
سلام دوست من
پایتون یک زبان برنامه نویسی است
هوش مصنوعی یک تکنولوژی قدرتمند است
من برنامه نویسی را دوست دارم
""" * 100

# 2. Tokenizer
tokenizer = CharacterTokenizer(text)
data = torch.tensor(
    tokenizer.encode(text),
    dtype=torch.long,
    device=device
)
# 3. Prepare input and target
x = data[:-1].unsqueeze(0)
y = data[1:].unsqueeze(0)
# 4. Create model
model = BigramLanguageModel(
    tokenizer.vocab_size
).to(device)
# 5. Optimizer
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.01
)
# 6. Training loop
for step in range(5000):
    logits = model(x)
    B, T, C = logits.shape
    loss = F.cross_entropy(
        logits.reshape(B * T, C),
        y.reshape(B * T)
    )
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 100 == 0:
        print(
            f"Step: {step} | "
            f"Loss: {loss.item():.4f}"
        )
# 7. Text generation
model.eval()
context = torch.tensor(
    [tokenizer.encode("سلام")],
    dtype=torch.long,
    device=device
)
generated = model.generate(
    context,
    max_new_tokens=100
)
result = tokenizer.decode(
    generated[0].tolist()
)
print("\nGenerated text:")
print(result)
# 8. Parameter count
print(
    "\nParameters:",
    sum(p.numel() for p in model.parameters())
)
