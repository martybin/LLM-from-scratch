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
HEAD_DIM = EMBEDDING_DIM // NUM_HEADS
HIDDEN_DIM = 1024
MAX_SEQ_LEN = 256
DROPOUT = 0.1
NORM_EPS = 1e-6
USE_ROPE = True
USE_RMS_NORM = True
USE_SWIGLU = True
TIE_WEIGHTS = True

# Future training settings
LEARNING_RATE = 3e-4
GRADIENT_ACCUMULATION_STEPS = 4