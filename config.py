import torch

# Hardware
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Paths
TRAIN_PATH = "data/train.txt"
VALIDATION_PATH = "data/validation.txt"
TOKENIZER_PATH = "tokenizer/tokenizer.json"

# Dataset settings
CONTEXT_LENGTH = 16
BATCH_SIZE = 4
STRIDE = 1

# Future transformer architecture
EMBEDDING_DIM = 384
NUM_HEADS = 6
NUM_LAYERS = 6
DROPOUT = 0.1

# Future training settings
LEARNING_RATE = 3e-4
GRADIENT_ACCUMULATION_STEPS = 4