import numpy as np
import torch

from Auto_Diff.Tensor import Tensor
from Neural_Network.Attention.Multi_Head_Attention import Multi_Head_Attention


# ============================================================
# PyTorch reference implementation
# ============================================================

def torch_mha(X, W_Q, W_K, W_V, W_O, num_heads, d_k, d_v, causal):

    B, T, _ = X.shape

    Q = X @ W_Q
    K = X @ W_K
    V = X @ W_V

    Q = Q.reshape(B, T, num_heads, d_k).permute(0, 2, 1, 3)
    K = K.reshape(B, T, num_heads, d_k).permute(0, 2, 1, 3)
    V = V.reshape(B, T, num_heads, d_v).permute(0, 2, 1, 3)

    S = (Q @ K.transpose(-2, -1)) / np.sqrt(d_k)

    if causal:
        mask = torch.triu(
            torch.ones(T, T, dtype=torch.bool, device=X.device),
            diagonal=1
        )
        S = S.masked_fill(mask, float("-inf"))

    A = torch.softmax(S, dim=-1)

    Z = A @ V
    Z = Z.permute(0, 2, 1, 3).reshape(B, T, num_heads * d_v)

    O = Z @ W_O

    return O


# ============================================================
# Numerical comparison utility
# ============================================================

def compare(name, custom, reference, atol=1e-10, rtol=1e-8):

    assert custom.shape == reference.shape, (
        f"{name}: shape mismatch"
    )

    assert np.all(np.isfinite(custom)), (
        f"{name}: non-finite values detected"
    )

    assert np.all(np.isfinite(reference)), (
        f"{name}: non-finite reference values detected"
    )

    max_error = np.max(np.abs(custom - reference))

    relative_error = (
        np.linalg.norm(custom - reference)
        / max(np.linalg.norm(reference), 1e-15)
    )

    passed = np.allclose(
        custom, reference, atol=atol, rtol=rtol
    )

    print(
        f"{name:<20s} "
        f"max error: {max_error:.3e}    "
        f"relative error: {relative_error:.3e}    "
        f"{'PASS' if passed else 'FAIL'}"
    )

    assert passed, f"{name} comparison failed."


# ============================================================
# Forward and backward comparison
# ============================================================

def test_forward_backward(causal):

    print("\n" + "=" * 75)
    print(f"Forward and Backward Test | causal = {causal}")
    print("=" * 75)

    np.random.seed(42)

    # Deliberately use different dimensions to expose axis errors.
    B = 2
    T = 5
    d_model = 8
    num_heads = 3
    d_k = 4
    d_v = 6

    # --------------------------------------------------------
    # Custom implementation
    # --------------------------------------------------------

    mha = Multi_Head_Attention(
        d_model=d_model,
        num_heads=num_heads,
        d_k=d_k,
        d_v=d_v,
        causal=causal
    )

    X_data = np.random.randn(B, T, d_model)

    X = Tensor(X_data, requires_grad=True)

    O = mha.forward(X)

    assert O.data.shape == (B, T, d_model)
    assert np.all(np.isfinite(O.data))

    print(f"Output shape: {O.data.shape}    PASS")

    # --------------------------------------------------------
    # PyTorch implementation
    # Copy exactly the same input and parameter values.
    # --------------------------------------------------------

    def to_torch(data):
        return torch.tensor(
            data,
            dtype=torch.float64,
            requires_grad=True
        )

    X_torch = to_torch(X_data)

    W_Q_torch = to_torch(mha.W_Q.data)
    W_K_torch = to_torch(mha.W_K.data)
    W_V_torch = to_torch(mha.W_V.data)
    W_O_torch = to_torch(mha.W_O.data)

    O_torch = torch_mha(
        X_torch,
        W_Q_torch,
        W_K_torch,
        W_V_torch,
        W_O_torch,
        num_heads,
        d_k,
        d_v,
        causal
    )

    # --------------------------------------------------------
    # Forward comparison
    # --------------------------------------------------------

    compare(
        "Forward output",
        O.data,
        O_torch.detach().numpy()
    )

    # --------------------------------------------------------
    # Construct a scalar loss using a random upstream gradient.
    # --------------------------------------------------------

    G = np.random.randn(B, T, d_model)

    G_custom = Tensor(G, requires_grad=False)
    G_torch = torch.tensor(G, dtype=torch.float64)

    loss = (O * G_custom).sum()
    loss_torch = (O_torch * G_torch).sum()

    compare(
        "Loss",
        loss.data,
        loss_torch.detach().numpy()
    )

    # --------------------------------------------------------
    # Backward propagation
    # --------------------------------------------------------

    loss.backward()
    loss_torch.backward()

    print("\nGradient comparison:")

    compare(
        "X.grad",
        X.grad,
        X_torch.grad.detach().numpy()
    )

    compare(
        "W_Q.grad",
        mha.W_Q.grad,
        W_Q_torch.grad.detach().numpy()
    )

    compare(
        "W_K.grad",
        mha.W_K.grad,
        W_K_torch.grad.detach().numpy()
    )

    compare(
        "W_V.grad",
        mha.W_V.grad,
        W_V_torch.grad.detach().numpy()
    )

    compare(
        "W_O.grad",
        mha.W_O.grad,
        W_O_torch.grad.detach().numpy()
    )

    print("\nForward and backward tests passed.")


# ============================================================
# Causality test
# ============================================================

def test_causality():

    print("\n" + "=" * 75)
    print("Causality Test")
    print("=" * 75)

    np.random.seed(123)

    B = 2
    T = 5
    d_model = 8
    num_heads = 3
    d_k = 4
    d_v = 6

    mha = Multi_Head_Attention(
        d_model=d_model,
        num_heads=num_heads,
        d_k=d_k,
        d_v=d_v,
        causal=True
    )

    X1 = np.random.randn(B, T, d_model)
    X2 = X1.copy()

    # Modify only future tokens.
    split = 3

    X2[:, split:, :] += (
        10.0 * np.random.randn(B, T - split, d_model)
    )

    O1 = mha.forward(
        Tensor(X1, requires_grad=False)
    ).data

    O2 = mha.forward(
        Tensor(X2, requires_grad=False)
    ).data

    # Earlier outputs must not depend on future tokens.
    compare(
        "Past token outputs",
        O1[:, :split, :],
        O2[:, :split, :]
    )

    future_error = np.max(
        np.abs(O1[:, split:, :] - O2[:, split:, :])
    )

    print(f"Future output change: {future_error:.3e}")

    assert future_error > 1e-8

    print("Causality test passed.")


# ============================================================
# Batch independence test
# ============================================================

def test_batch_independence():

    print("\n" + "=" * 75)
    print("Batch Independence Test")
    print("=" * 75)

    np.random.seed(456)

    B = 2
    T = 5
    d_model = 8

    mha = Multi_Head_Attention(
        d_model=d_model,
        num_heads=3,
        d_k=4,
        d_v=6,
        causal=True
    )

    X1 = np.random.randn(B, T, d_model)
    X2 = X1.copy()

    # Modify only the second sequence in the batch.
    X2[1] += 10.0 * np.random.randn(T, d_model)

    O1 = mha.forward(
        Tensor(X1, requires_grad=False)
    ).data

    O2 = mha.forward(
        Tensor(X2, requires_grad=False)
    ).data

    # The first sequence must remain unchanged.
    compare(
        "Independent batch",
        O1[0],
        O2[0]
    )

    print("Batch independence test passed.")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    test_forward_backward(causal=False)
    test_forward_backward(causal=True)

    test_causality()
    test_batch_independence()

    print("\n" + "=" * 75)
    print("ALL MULTI-HEAD ATTENTION TESTS PASSED")
    print("=" * 75)
