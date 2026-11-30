import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.tensor(3.0, device=device)
target = torch.tensor(6.0, device=device)
w = torch.tensor(0.0, requires_grad=True, device=device)
learning_rate = 0.02

for step in range(20):
    # Forward pass
    prediction = x * w
    # Calculate loss
    loss = (prediction - target) ** 2
    # Backpropagation
    loss.backward()

    print(
        f"Step: {step:02d} | "
        f"Weight: {w.item():.6f} | "
        f"Prediction: {prediction.item():.6f} | "
        f"Loss: {loss.item():.6f} | "
        f"Gradient: {w.grad.item():.6f}"
    )
    # Update weight
    with torch.no_grad():
        w -= learning_rate * w.grad
    # Reset gradient
    w.grad.zero_()

print("\nFinal Weight:", w.item())
print("Final Prediction:", (x * w).item())
