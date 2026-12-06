import torch
from torch.utils.data import DataLoader
from training.dataset import LLMTrainingDataset


def create_dataloader(
    text,
    tokenizer,
    batch_size=8,
    context_length=256,
    stride=1,
    shuffle=True,
    drop_last=True,
    num_workers=0
):
    dataset = LLMTrainingDataset(text=text, tokenizer=tokenizer, context_length=context_length, stride=stride)
    if len(dataset) == 0:
        raise ValueError("Not enough tokens for the selected context length")

    if drop_last and len(dataset) < batch_size:
        raise ValueError("Dataset is smaller than batch size")

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    return dataloader
