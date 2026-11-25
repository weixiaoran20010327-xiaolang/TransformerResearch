import numpy as np

from Auto_Diff.Tensor import Tensor
from Neural_Network.Optimizers.Limited_Memory_BFGS import L_BFGS


# Reproducible data
rng = np.random.default_rng(42)

X_data = rng.normal(size=(100, 2))
W_true = np.array([[2.0], [-3.0]])
Y_data = X_data @ W_true

X = Tensor(X_data, requires_grad=False)
Y = Tensor(Y_data, requires_grad=False)

# Trainable parameter
W = Tensor(
    rng.normal(size=(2, 1)),
    requires_grad=True
)


def forward():
    prediction = X @ W
    return ((prediction - Y) ** 2).mean()


optimizer = L_BFGS(
    parameters=[W],
    forward=forward,
    lr=1.0,
    history_size=15,
    max_linesearch=20,
    tolerance_grad=1e-8
)

for iteration in range(100):

    loss = optimizer.step()

    if loss is None:
        print("Optimization stopped: line search failed.")
        break

    print(f"Iteration {iteration + 1}: Loss = {loss:.10e}")

    if loss < 1e-12:
        break


print("\nTrue W:")
print(W_true)

print("\nEstimated W:")
print(W.data)

print("\nParameter error:")
print(np.linalg.norm(W.data - W_true))
