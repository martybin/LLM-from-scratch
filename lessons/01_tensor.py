import torch

scalar = torch.tensor(5)
vector = torch.tensor([1, 2, 3, 4])
matrix = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])

tensor = torch.tensor([
    [
        [1, 2],
        [3, 4]
    ],
    [
        [5, 6],
        [7, 8]
    ]
])

embedding_table = torch.randn(4, 8)

tokens = torch.tensor([
    [0, 1, 2],
    [0, 1, 3]
])

x = embedding_table[tokens]

print(f'x: {x}')
print(f'x shape: {x.shape}')
print(f'embedding_table shape: {embedding_table.shape}')
print("Scalar:", scalar.shape)
print("Vector:", vector.shape)
print("Matrix:", matrix.shape)
print("Tensor:", tensor.shape)
