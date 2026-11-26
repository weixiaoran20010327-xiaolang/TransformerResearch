import numpy as np

from Auto_Diff.Tensor import Tensor

class Single_Head_Causal_SelfAttention:
     
    def __init__(self, d_model, d_k, d_v):
        self.d_model = d_model
        self.d_k = d_k
        self.d_v = d_v

        std_qk = np.sqrt(2.0 / (d_model + d_k))
        std_v  = np.sqrt(2.0 / (d_model + d_v))
        
        # Query projection matrix: determines what information a token seeks.
        self.W_Q = Tensor(
            np.random.randn(d_model, d_k) * std_qk,
            requires_grad=True
        )
        
        # Key projection matrix: determines how a token is matched by other tokens.
        self.W_K = Tensor(
            np.random.randn(d_model, d_k) * std_qk,
            requires_grad=True
        )

        # Value projection matrix: determines what information a token provides.
        self.W_V = Tensor(
            np.random.randn(d_model, d_v) * std_v,
            requires_grad=True
        )

    def forward(self, inputs):
        inputs = inputs if isinstance(inputs, Tensor) else Tensor(inputs, requires_grad=False)

        # Validate input dimensions.
        if inputs.data.ndim != 2:
            raise ValueError("Input must be a 2D tensor.")

        if inputs.data.shape[1] != self.d_model:
            raise ValueError(
                f"Expected input dimension {self.d_model}, "
                f"but got {inputs.data.shape[1]}."
            )

        if inputs.data.shape[0] == 0:
            raise ValueError("Input sequence must not be empty.")

        Q = inputs @ self.W_Q
        K = inputs @ self.W_K
        V = inputs @ self.W_V

        S = (Q @ K.T) / np.sqrt(self.d_k)

        # Construct the causal mask.
        T = inputs.data.shape[0]

        C = np.triu(np.full((T, T), -np.inf), k=1)

        # Apply the causal mask before softmax.
        S = S + Tensor(C, requires_grad=False)

        # Normalize attention scores along the key dimension.
        A = S.softmax(axis=-1)

        # Aggregate value representations using attention weights.
        Z = A @ V

        return Z

    def parameters(self):
        return [self.W_Q, self.W_K, self.W_V]


if __name__ == "__main__":

    import torch

    np.random.seed(42)

    T = 5
    d_model = 8
    d_k = 4
    d_v = 6

    attention = Single_Head_Causal_SelfAttention(
        d_model, d_k, d_v
    )

    X = np.random.randn(T, d_model)

    Z = attention.forward(X)

    print("Output shape:", Z.data.shape)
    print("Output:\n", Z.data)

    assert Z.data.shape == (T, d_v)
    assert np.all(np.isfinite(Z.data))

    print("Forward test passed.")

        # Causality test.
    X_modified = X.copy()

    # Modify future tokens.
    X_modified[3:] += 10.0

    Z_modified = attention.forward(X_modified)

    error = np.max(
        np.abs(Z.data[:3] - Z_modified.data[:3])
    )

    print("Causality error:", error)

    assert np.allclose(
        Z.data[:3],
        Z_modified.data[:3],
        atol=1e-12,
        rtol=0.0
    )

    print("Causality test passed.")

    # Custom automatic differentiation.
    X_ad = Tensor(X.copy(), requires_grad=True)

    Z_ad = attention.forward(X_ad)

    loss_ad = (Z_ad * Z_ad).sum()
    loss_ad.backward()

    # PyTorch reference implementation.
    X_pt = torch.tensor(
        X, dtype=torch.float64, requires_grad=True
    )

    W_Q_pt = torch.tensor(
        attention.W_Q.data,
        dtype=torch.float64,
        requires_grad=True
    )

    W_K_pt = torch.tensor(
        attention.W_K.data,
        dtype=torch.float64,
        requires_grad=True
    )

    W_V_pt = torch.tensor(
        attention.W_V.data,
        dtype=torch.float64,
        requires_grad=True
    )

    Q_pt = X_pt @ W_Q_pt
    K_pt = X_pt @ W_K_pt
    V_pt = X_pt @ W_V_pt

    S_pt = (Q_pt @ K_pt.T) / np.sqrt(d_k)

    C_pt = torch.triu(
        torch.full((T, T), -torch.inf, dtype=torch.float64),
        diagonal=1
    )

    A_pt = torch.softmax(S_pt + C_pt, dim=-1)

    Z_pt = A_pt @ V_pt

    loss_pt = (Z_pt * Z_pt).sum()
    loss_pt.backward()

    # Compare forward results.
    np.testing.assert_allclose(
        Z_ad.data,
        Z_pt.detach().numpy(),
        atol=1e-10,
        rtol=1e-10
    )

    # Compare gradients.
    for name, custom, reference in [
        ("X", X_ad, X_pt),
        ("W_Q", attention.W_Q, W_Q_pt),
        ("W_K", attention.W_K, W_K_pt),
        ("W_V", attention.W_V, W_V_pt)
    ]:
        error = np.max(
            np.abs(custom.grad - reference.grad.numpy())
        )

        print(f"{name} gradient error: {error:.3e}")

        np.testing.assert_allclose(
            custom.grad,
            reference.grad.numpy(),
            atol=1e-10,
            rtol=1e-10
        )

    print("Backward test passed.")