import numpy as np

from Auto_Diff.Tensor import Tensor

class Single_Head_SelfAttention:
     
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

    # Initialize custom attention.
    attention = Single_Head_SelfAttention(d_model, d_k, d_v)

    # Initialize input tensor.
    X = Tensor(np.random.randn(T, d_model), requires_grad=True)

    # Custom forward propagation.
    Z = attention.forward(X)

    # Custom backward propagation.
    loss = 0.5 * (Z * Z).sum()
    loss.backward()

    # Copy tensors with identical numerical values.
    X_torch = torch.tensor(
        X.data, dtype=torch.float64, requires_grad=True
    )

    W_Q_torch = torch.tensor(
        attention.W_Q.data, dtype=torch.float64, requires_grad=True
    )

    W_K_torch = torch.tensor(
        attention.W_K.data, dtype=torch.float64, requires_grad=True
    )

    W_V_torch = torch.tensor(
        attention.W_V.data, dtype=torch.float64, requires_grad=True
    )

    # PyTorch reference implementation.
    Q_torch = X_torch @ W_Q_torch
    K_torch = X_torch @ W_K_torch
    V_torch = X_torch @ W_V_torch

    S_torch = (Q_torch @ K_torch.T) / np.sqrt(d_k)

    A_torch = torch.softmax(S_torch, dim=-1)

    Z_torch = A_torch @ V_torch

    loss_torch = 0.5 * (Z_torch ** 2).sum()

    loss_torch.backward()

    pairs = [
    ("W_Q", attention.W_Q, W_Q_torch),
    ("W_K", attention.W_K, W_K_torch),
    ("W_V", attention.W_V, W_V_torch),
    ("X", X, X_torch)
    ]

    for name, custom, reference in pairs:

        grad_custom = custom.grad
        grad_torch = reference.grad.detach().numpy()

        error = np.max(np.abs(grad_custom - grad_torch))

        print(f"{name} gradient error: {error:.6e}")

        np.testing.assert_allclose(
            grad_custom,
            grad_torch,
            rtol=1e-10,
            atol=1e-12
        )

    print("PyTorch gradient verification passed.")