from Neural_Network.Layers.Multi_Layer_Perception import MLP


class Feed_Forward_Network:

    def __init__(self, d_model, d_ff, activation="relu"):

        self.d_model = d_model
        self.d_ff = d_ff

        # Position-wise feed-forward network
        # d_model -> d_ff -> d_model
        self.FFN = MLP(n_inputs=d_model, layer_sizes=[d_ff, d_model], activation=activation)

    def forward(self, inputs):
        return self.FFN.forward(inputs)

    def parameters(self):
        return self.FFN.parameters()





if __name__ == "__main__":

    import numpy as np
    import torch
    from Auto_Diff.Tensor import Tensor

    np.random.seed(42)
    torch.manual_seed(42)

    B = 2
    T = 5
    d_model = 8
    d_ff = 32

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

    # Random upstream gradient
    G = np.random.randn(B, T, d_model)

    # Our implementation
    X = Tensor(X_data.copy(), requires_grad=True)

    ffn = Feed_Forward_Network(
        d_model, d_ff, activation="relu"
    )

    W1, b1, W2, b2 = ffn.parameters()

    # Use nonzero biases for a more comprehensive test
    b1.data[...] = np.random.randn(*b1.data.shape)
    b2.data[...] = np.random.randn(*b2.data.shape)

    Y = ffn.forward(X)

    assert Y.data.shape == (B, T, d_model)

    loss = (Y * Tensor(G, requires_grad=False)).sum()
    loss.backward()

    # PyTorch reference
    X_torch = torch.tensor(
        X_data,
        dtype=torch.float64,
        requires_grad=True
    )

    ffn_torch = torch.nn.Sequential(
        torch.nn.Linear(d_model, d_ff),
        torch.nn.ReLU(),
        torch.nn.Linear(d_ff, d_model)
    ).double()

    # Copy parameters into PyTorch
    with torch.no_grad():

        ffn_torch[0].weight.copy_(
            torch.tensor(W1.data.T, dtype=torch.float64)
        )

        ffn_torch[0].bias.copy_(
            torch.tensor(
                b1.data.reshape(-1),
                dtype=torch.float64
            )
        )

        ffn_torch[2].weight.copy_(
            torch.tensor(W2.data.T, dtype=torch.float64)
        )

        ffn_torch[2].bias.copy_(
            torch.tensor(
                b2.data.reshape(-1),
                dtype=torch.float64
            )
        )

    Y_torch = ffn_torch(X_torch)

    G_torch = torch.tensor(G, dtype=torch.float64)

    loss_torch = (Y_torch * G_torch).sum()
    loss_torch.backward()

    # Forward comparison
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

    # Backward comparison
    check(
        "Input gradient",
        X.grad,
        X_torch.grad.numpy()
    )

    check(
        "W1 gradient",
        W1.grad,
        ffn_torch[0].weight.grad.numpy().T
    )

    check(
        "b1 gradient",
        b1.grad,
        ffn_torch[0].bias.grad.numpy().reshape(b1.data.shape)
    )

    check(
        "W2 gradient",
        W2.grad,
        ffn_torch[2].weight.grad.numpy().T
    )

    check(
        "b2 gradient",
        b2.grad,
        ffn_torch[2].bias.grad.numpy().reshape(b2.data.shape)
    )

    # ==================================================
    # Test 2: Token independence
    # ==================================================

    print("\n========== Token Independence ==========\n")

    Y_original = ffn.forward(X_data).data

    X_modified = X_data.copy()

    # Modify only the third token
    X_modified[:, 2, :] += (
        10.0 * np.random.randn(B, d_model)
    )

    Y_modified = ffn.forward(X_modified).data

    unchanged_tokens = [0, 1, 3, 4]

    check(
        "Unchanged tokens",
        Y_modified[:, unchanged_tokens, :],
        Y_original[:, unchanged_tokens, :]
    )

    # ==================================================
    # Test 3: Batch independence
    # ==================================================

    print("\n========== Batch Independence ==========\n")

    X_modified = X_data.copy()

    # Modify only the second batch
    X_modified[1, :, :] += (
        10.0 * np.random.randn(T, d_model)
    )

    Y_modified = ffn.forward(X_modified).data

    check(
        "Unchanged batch",
        Y_modified[0],
        Y_original[0]
    )

    # ==================================================
    # Test 4: Parameter count
    # ==================================================

    print("\n========== Parameter Count ==========\n")

    actual_count = sum(
        p.data.size for p in ffn.parameters()
    )

    expected_count = (
        2 * d_model * d_ff + d_ff + d_model
    )

    assert actual_count == expected_count

    print(f"Actual parameter count:   {actual_count}")
    print(f"Expected parameter count: {expected_count}")
    print("Parameter count: PASS")

    print("\n==========================================")
    print("All Feed-Forward Network tests passed!")
    print("==========================================\n")
