import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
import config
from tokenizer.bpe import BPETokenizer
from training.dataloader import create_dataloader

torch.manual_seed(42)

# 1. Load our custom tokenizer
tokenizer = BPETokenizer.load(config.TOKENIZER_PATH)
# 2. Read datasets
train_text = Path(config.TRAIN_PATH).read_text(encoding="utf-8")
val_text = Path(config.VALIDATION_PATH).read_text(encoding="utf-8")
# 3. Create training dataloader
train_loader = create_dataloader(
    text=train_text,
    tokenizer=tokenizer,
    batch_size=config.BATCH_SIZE,
    context_length=config.CONTEXT_LENGTH,
    stride=config.STRIDE,
    shuffle=True,
    drop_last=True
)
# 4. Create validation dataloader
val_loader = create_dataloader(
    text=val_text,
    tokenizer=tokenizer,
    batch_size=config.BATCH_SIZE,
    context_length=config.CONTEXT_LENGTH,
    stride=config.CONTEXT_LENGTH,
    shuffle=False,
    drop_last=False
)
# 5. Display information
print("=" * 50)
print("Device:", config.DEVICE)
print("Vocabulary Size:", tokenizer.vocab_size)
print("Training Tokens:", len(train_loader.dataset.tokens))
print("Validation Tokens:", len(val_loader.dataset.tokens))
print("Training Samples:", len(train_loader.dataset))
print("Validation Samples:", len(val_loader.dataset))
print("Training Batches:", len(train_loader))
print("Validation Batches:", len(val_loader))
# 6. Get first batch
x, y = next(iter(train_loader))

print("\nInput X:")
print(x)
print("\nTarget Y:")
print(y)
print("\nInput Shape:", x.shape)
print("Target Shape:", y.shape)
print("Data Type:", x.dtype)
# 7. Decode first training sample
print("\nDecoded X:", tokenizer.decode(x[0].tolist()))
print("\nDecoded Y:", tokenizer.decode(y[0].tolist()))
# 8. Validate target shifting
assert torch.equal(x[:, 1:], y[:, :-1])
assert x.shape == y.shape
assert x.dtype == torch.long
assert x.min().item() >= 0
assert y.min().item() >= 0
assert x.max().item() < tokenizer.vocab_size
assert y.max().item() < tokenizer.vocab_size

print("\nDataset Test: PASSED")
# 9. Move tensors to GPU
x = x.to(config.DEVICE, non_blocking=True)
y = y.to(config.DEVICE, non_blocking=True)

print("\nInput Device:", x.device)
print("Target Device:", y.device)
print("=" * 50)
