# ============================================================
# Experiment 1: Training a Tensor-Based Neural Network
# ============================================================
#
# Objective:
# Train a Multi-Layer Perceptron (MLP) to approximate a
# nonlinear function using our self-implemented Tensor-based
# automatic differentiation engine.
#
# Target function:
#     y = sin(2x1)cos(x2) + 0.3x1^2 + 0.2x2^2
#
# Neural Network:
#     Input dimension: 2
#     Hidden layers: [16, 16]
#     Output dimension: 1
#     Activation function: Tanh
#
# Training Procedure:
#     1. Generate training data.
#     2. Initialize the MLP model.
#     3. Perform forward propagation.
#     4. Compute the Mean Squared Error (MSE) loss.
#     5. Compute gradients using reverse-mode AD.
#     6. Update parameters using gradient descent (SGD).
#     7. Monitor training loss and evaluate predictions.
#
# Purpose:
# Verify the correctness of Tensor operations, broadcasting,
# reverse-mode automatic differentiation, and neural network
# parameter optimization.
#
# ============================================================

import numpy as np
import matplotlib.pyplot as plt

from Auto_Diff.Tensor import Tensor
from Neural_Network.Layers.Multi_Layer_Perception_TensorBased import Tensor_based_MLP

# optimizors
from Neural_Network.Optimizers.Stochastic_Gradient_Descent import SGD
from Neural_Network.Optimizers.Momentum_Gradient_Descent import Momentum
from Neural_Network.Optimizers.Adaptive_Moment_Estimation import Adam

# ==================================================
# 1. Generate training and testing data
# ==================================================
np.random.seed(20010327)

N_train = 200
X_train = np.random.uniform(-2, 2, (N_train, 2))
Y_train = (np.sin(2 * X_train[:, 0]) * np.cos(X_train[:, 1]) +
           0.3 * X_train[:, 0]**2 + 0.2 * X_train[:, 1]**2)

N_test = 100
X_test = np.random.uniform(-2, 2, (N_test, 2))
Y_test = (np.sin(2 * X_test[:, 0]) * np.cos(X_test[:, 1]) +
           0.3 * X_test[:, 0]**2 + 0.2 * X_test[:, 1]**2)

# ==================================================
# 2. Initialize the MLP model
# ==================================================
n_inputs = 2; layer_sizes = [16, 16, 16, 16, 1]
Model = Tensor_based_MLP(n_inputs, layer_sizes, activation="tanh")

num_parameters = sum(p.data.size for p in Model.parameters())
print("Number of trainable parameters:", num_parameters)

# ==================================================
# 3. Perform forward propagation.
# ==================================================
def predict(Model, x):

    x = Tensor(x)
    y_pred = Model.forward(x)

    return y_pred

# ==================================================
# 4. Compute the Mean Squared Error (MSE) loss.
# ==================================================
def compute_loss(Model, X, Y):

    Y_pred = predict(Model, X)
    Y = Tensor(Y.reshape(-1, 1))

    return ((Y - Y_pred) ** 2).mean()

# ==================================================
# 5. Train the MLP using gradient descent
# ==================================================

learning_rate = 0.02
max_epochs = 10000

loss_history = []

#optimizer = SGD(Model.parameters(), learning_rate)

#optimizer = Momentum(Model.parameters(), lr=0.02, beta=0.9)

optimizer = Adam(Model.parameters(), lr=0.0005, beta1=0.9, beta2=0.999, epsilon=1e-8)

for epoch in range(max_epochs):

    optimizer.zero_grad()

    # Forward propagation and MSE loss
    loss = compute_loss(Model, X_train, Y_train)

    # Reverse-mode automatic differentiation
    loss.backward()

    # Gradient descent parameter update
    optimizer.step()

    # Record loss
    loss_history.append(float(loss.data))

    if epoch % 50 == 0:
        print(f"Epoch {epoch:4d} | Loss = {float(loss.data):.8f}")

# ==================================================
# 6. Evaluate the trained neural network
# ==================================================

Y_pred_train = predict(Model, X_train).data.reshape(-1)
Y_pred_test = predict(Model, X_test).data.reshape(-1)

train_mse = np.mean((Y_pred_train - Y_train) ** 2)
test_mse = np.mean((Y_pred_test - Y_test) ** 2)

print("\n========== Final Evaluation ==========")
print(f"Training MSE: {train_mse:.8f}")
print(f"Testing MSE:  {test_mse:.8f}")


# ==================================================
# 7. Plot training loss
# ==================================================

plt.figure(figsize=(8, 5))

plt.plot(loss_history, linewidth=2, label="Training Loss")

plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error")
plt.title("Tensor-Based MLP Training Loss")

plt.yscale("log")
plt.grid(True, alpha=0.3)
plt.legend()

plt.tight_layout()
plt.show()


# ==================================================
# 8. Compare true and predicted function surfaces
# ==================================================

grid_size = 80

x1 = np.linspace(-2, 2, grid_size)
x2 = np.linspace(-2, 2, grid_size)

X1, X2 = np.meshgrid(x1, x2)

X_grid = np.column_stack((X1.ravel(), X2.ravel()))

# True function
Y_true_grid = (
    np.sin(2 * X_grid[:, 0]) * np.cos(X_grid[:, 1])
    + 0.3 * X_grid[:, 0] ** 2
    + 0.2 * X_grid[:, 1] ** 2
)

# Neural network prediction
Y_pred_grid = predict(Model, X_grid).data.reshape(-1)

Z_true = Y_true_grid.reshape(grid_size, grid_size)
Z_pred = Y_pred_grid.reshape(grid_size, grid_size)

fig = plt.figure(figsize=(14, 6))

# True surface
ax1 = fig.add_subplot(121, projection="3d")

ax1.plot_surface(
    X1, X2, Z_true,
    cmap="viridis",
    edgecolor="none"
)

ax1.set_title("Ground Truth Function")
ax1.set_xlabel("x1")
ax1.set_ylabel("x2")
ax1.set_zlabel("y")

# Predicted surface
ax2 = fig.add_subplot(122, projection="3d")

ax2.plot_surface(
    X1, X2, Z_pred,
    cmap="viridis",
    edgecolor="none"
)

ax2.set_title("Tensor-Based MLP Prediction")
ax2.set_xlabel("x1")
ax2.set_ylabel("x2")
ax2.set_zlabel("y")

# Use the same z-axis limits for a fair comparison
z_min = min(Z_true.min(), Z_pred.min())
z_max = max(Z_true.max(), Z_pred.max())

ax1.set_zlim(z_min, z_max)
ax2.set_zlim(z_min, z_max)

plt.tight_layout()
plt.show()


# ==================================================
# 9. Prediction accuracy on testing data
# ==================================================

plt.figure(figsize=(7, 6))

plt.scatter(
    Y_test,
    Y_pred_test,
    alpha=0.7,
    label="Test Predictions"
)

y_min = min(Y_test.min(), Y_pred_test.min())
y_max = max(Y_test.max(), Y_pred_test.max())

plt.plot(
    [y_min, y_max],
    [y_min, y_max],
    "r--",
    linewidth=2,
    label="Perfect Prediction"
)

plt.xlabel("Ground Truth")
plt.ylabel("Predicted Value")
plt.title(f"Prediction Accuracy (Test MSE = {test_mse:.6f})")

plt.grid(True, alpha=0.3)
plt.legend()
plt.axis("equal")

plt.tight_layout()
plt.show()

