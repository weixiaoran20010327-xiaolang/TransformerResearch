import numpy as np
from Auto_Diff.Tensor import Tensor

class Layer_Normalization:

    def __init__(self, d_model, eps=1e-5):
        self.d_model = d_model
        if d_model <= 0:
            raise ValueError("d_model must be positive.")
        
        self.eps = eps
        if eps <= 0:
            raise ValueError("eps must be positive.")
        
        self.gamma = Tensor(np.ones(d_model), requires_grad=True)

        self.beta = Tensor( np.zeros(d_model), requires_grad=True)

    def forward(self, inputs):
        inputs = inputs if isinstance(inputs, Tensor) else Tensor(inputs, requires_grad=False)

        if inputs.data.ndim != 3:
            raise ValueError("Input must be a 3D tensor (B, T, d_model).")
        
        if inputs.data.shape[-1] != self.d_model:
            raise ValueError("Input feature dimension must match d_model.")

        mean = inputs.mean(axis=-1, keepdims=True)
        centered = inputs - mean
        var = (centered ** 2).mean(axis=-1, keepdims=True)

        normalized = centered / (var + self.eps) ** 0.5
        LN = self.gamma * normalized + self.beta

        return LN

    def parameters(self):
        return [self.gamma, self.beta]
        



if __name__ == "__main__":

    import torch

    np.random.seed(42)
    torch.manual_seed(42)

    B = 2
    T = 5
    d_model = 8
    eps = 1e-5

    atol = 1e-10
    rtol = 1e-8

    def check(name, actual, expected):

        assert actual.shape == expected.shape, \
            f"{name}: shape mismatch"

        assert np.all(np.isfinite(actual)), \
            f"{name}: non-finite values detected"

        max_error = np.max(np.abs(actual - expected))

        relative_error = (
            np.linalg.norm(actual - expected)
            / max(np.linalg.norm(expected), 1e-15)
        )

        np.testing.assert_allclose(
            actual, expected,
            atol=atol, rtol=rtol
        )

        print(
            f"{name:<25}"
            f"Max error: {max_error:.3e}    "
            f"Relative error: {relative_error:.3e}    PASS"
        )

    # ==================================================
    # Test 1: Forward and backward against PyTorch
    # ==================================================

    print("\n========== Forward and Backward ==========\n")

    X_data = np.random.randn(B, T, d_model)
    gamma_data = np.random.randn(d_model)
    beta_data = np.random.randn(d_model)

    # Random upstream gradient
    G = np.random.randn(B, T, d_model)

    # Our implementation
    X = Tensor(X_data.copy(), requires_grad=True)

    ln = Layer_Normalization(d_model, eps=eps)

    ln.gamma.data[...] = gamma_data
    ln.beta.data[...] = beta_data

    Y = ln.forward(X)

    loss = (Y * Tensor(G, requires_grad=False)).sum()
    loss.backward()

    # PyTorch reference
    X_torch = torch.tensor(
        X_data,
        dtype=torch.float64,
        requires_grad=True
    )

    ln_torch = torch.nn.LayerNorm(
        d_model,
        eps=eps,
        elementwise_affine=True
    ).double()

    with torch.no_grad():
        ln_torch.weight.copy_(
            torch.tensor(gamma_data, dtype=torch.float64)
        )
        ln_torch.bias.copy_(
            torch.tensor(beta_data, dtype=torch.float64)
        )

    Y_torch = ln_torch(X_torch)

    G_torch = torch.tensor(G, dtype=torch.float64)

    loss_torch = (Y_torch * G_torch).sum()
    loss_torch.backward()

    # Compare forward results
    check(
        "Forward output",
        Y.data,
        Y_torch.detach().numpy()
    )

    check(
        "Loss",
        loss.data,
        loss_torch.detach().numpy()
    )

    # Compare backward gradients
    check(
        "Input gradient",
        X.grad,
        X_torch.grad.numpy()
    )

    check(
        "Gamma gradient",
        ln.gamma.grad,
        ln_torch.weight.grad.numpy()
    )

    check(
        "Beta gradient",
        ln.beta.grad,
        ln_torch.bias.grad.numpy()
    )

    # ==================================================
    # Test 2: Mean and variance
    # ==================================================

    print("\n========== Mean and Variance ==========\n")

    # Default gamma = 1, beta = 0
    ln_default = Layer_Normalization(d_model, eps=eps)

    Y_default = ln_default.forward(X_data).data

    output_mean = np.mean(
        Y_default, axis=-1, keepdims=True
    )

    output_var = np.var(
        Y_default, axis=-1, keepdims=True
    )

    input_var = np.var(
        X_data, axis=-1, keepdims=True
    )

    expected_var = input_var / (input_var + eps)

    check(
        "Output mean",
        output_mean,
        np.zeros_like(output_mean)
    )

    check(
        "Output variance",
        output_var,
        expected_var
    )

    # ==================================================
    # Test 3: Token independence
    # ==================================================

    print("\n========== Token Independence ==========\n")

    X_modified = X_data.copy()

    # Modify the last two tokens
    X_modified[:, 3:, :] += (
        10.0 * np.random.randn(B, T - 3, d_model)
    )

    Y_original = ln.forward(X_data).data
    Y_modified = ln.forward(X_modified).data

    # Earlier tokens must remain unchanged
    check(
        "Unchanged tokens",
        Y_modified[:, :3, :],
        Y_original[:, :3, :]
    )

    # ==================================================
    # Test 4: Batch independence
    # ==================================================

    print("\n========== Batch Independence ==========\n")

    X_modified = X_data.copy()

    # Modify only the second batch
    X_modified[1, :, :] += (
        10.0 * np.random.randn(T, d_model)
    )

    Y_modified = ln.forward(X_modified).data

    # The first batch must remain unchanged
    check(
        "Unchanged batch",
        Y_modified[0],
        Y_original[0]
    )

    # ==================================================
    # Test 5: Constant input and numerical stability
    # ==================================================

    print("\n========== Constant Input ==========\n")

    X_constant_data = np.full(
        (B, T, d_model), 3.0
    )

    X_constant = Tensor(
        X_constant_data.copy(),
        requires_grad=True
    )

    Y_constant = ln.forward(X_constant)

    # For constant input:
    # normalized = 0, therefore output = beta
    expected_output = np.broadcast_to(
        beta_data,
        (B, T, d_model)
    )

    check(
        "Constant input output",
        Y_constant.data,
        expected_output
    )

    loss_constant = (
        Y_constant * Tensor(G, requires_grad=False)
    ).sum()

    loss_constant.backward()

    # PyTorch reference for constant input
    ln_torch.zero_grad()

    X_constant_torch = torch.tensor(
        X_constant_data,
        dtype=torch.float64,
        requires_grad=True
    )

    Y_constant_torch = ln_torch(X_constant_torch)

    loss_constant_torch = (
        Y_constant_torch * G_torch
    ).sum()

    loss_constant_torch.backward()

    check(
        "Constant input gradient",
        X_constant.grad,
        X_constant_torch.grad.numpy()
    )

    check(
        "Constant gamma gradient",
        ln.gamma.grad,
        ln_torch.weight.grad.numpy()
    )

    check(
        "Constant beta gradient",
        ln.beta.grad,
        ln_torch.bias.grad.numpy()
    )

    print("\n==========================================")
    print("All Layer Normalization tests passed!")
    print("==========================================\n")
