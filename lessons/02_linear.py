import torch

class Linear:
    def __init__(self, in_features, out_features):
        self.weight = torch.randn(in_features, out_features)
        self.bias = torch.zeros(out_features)

    def forward(self, x):
        return x @ self.weight + self.bias

layer = Linear(in_features=3, out_features=2)
x = torch.tensor([
    [1.0, 2.0, 3.0]
])

output = layer.forward(x)

print("Input:", x.shape)
print("Weight:", layer.weight.shape)
print("Bias:", layer.bias.shape)
print("Output:", output.shape)

print(output)
