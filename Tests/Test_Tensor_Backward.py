import numpy as np
import torch

from Auto_Diff.Tensor import Tensor


np.random.seed(42)
torch.manual_seed(42)


def check_close(name, actual, expected, atol=1e-10, rtol=1e-10):
    actual = np.asarray(actual)
    expected = np.asarray(expected)

    assert actual.shape == expected.shape, (
        f"{name}: shape mismatch: "
        f"{actual.shape} vs {expected.shape}"
    )

    assert np.all(np.isfinite(actual)), (
        f"{name}: non-finite result"
    )

    error = np.max(np.abs(actual - expected))

    np.testing.assert_allclose(
        actual, expected, atol=atol, rtol=rtol
    )

    print(f"[PASS] {name:<45} Error: {error:.3e}")


def check_exception(name, func, expected_exception):
    try:
        func()
    except expected_exception:
        print(f"[PASS] {name}")
    else:
        raise AssertionError(
            f"{name}: expected {expected_exception.__name__}"
        )


# ============================================================
# 1. Scalar backward
# ============================================================

def test_scalar_backward():
    print("\n========== 1. Scalar Backward ==========\n")

    x = Tensor(3.0)
    y = x * x
    loss = y + x

    loss.backward()

    check_close("Scalar output", loss.data, 12.0)
    check_close("Scalar gradient", x.grad, 7.0)
    check_close("Intermediate gradient", y.grad, 1.0)
    check_close("Default cotangent", loss.grad, 1.0)

    # Single-element non-scalar tensor
    x = Tensor([3.0])
    y = x ** 2

    y.backward()

    check_close(
        "Single-element tensor",
        x.grad,
        np.array([6.0])
    )


# ============================================================
# 2. Custom VJP against PyTorch
# ============================================================

def test_custom_vjp():
    print("\n========== 2. Custom VJP ==========\n")

    X_data = np.random.randn(2, 5, 4)
    W_data = np.random.randn(4, 6)
    b_data = np.random.randn(1, 6)

    G = np.random.randn(2, 5, 6)

    X = Tensor(X_data)
    W = Tensor(W_data)
    b = Tensor(b_data)

    Y = (X @ W + b).tanh()

    Y.backward(cotangent=G)

    # PyTorch reference
    X_t = torch.tensor(
        X_data, dtype=torch.float64, requires_grad=True
    )
    W_t = torch.tensor(
        W_data, dtype=torch.float64, requires_grad=True
    )
    b_t = torch.tensor(
        b_data, dtype=torch.float64, requires_grad=True
    )

    G_t = torch.tensor(G, dtype=torch.float64)

    Y_t = torch.tanh(X_t @ W_t + b_t)
    Y_t.backward(G_t)

    check_close("Forward output", Y.data, Y_t.detach().numpy())
    check_close("Input VJP", X.grad, X_t.grad.numpy())
    check_close("Weight VJP", W.grad, W_t.grad.numpy())
    check_close("Broadcast bias VJP", b.grad, b_t.grad.numpy())
    check_close("Output cotangent", Y.grad, G)


# ============================================================
# 3. Leaf gradient accumulation
# ============================================================

def test_gradient_accumulation():
    print("\n========== 3. Gradient Accumulation ==========\n")

    w = Tensor(2.0)
    a = w ** 2
    loss = a ** 3

    loss.backward()

    check_close("First leaf gradient", w.grad, 192.0)
    check_close("First intermediate gradient", a.grad, 48.0)

    loss.backward()

    check_close("Accumulated leaf gradient", w.grad, 384.0)
    check_close("Reset intermediate gradient", a.grad, 48.0)
    check_close("Reset output gradient", loss.grad, 1.0)

    loss.backward()

    check_close("Third leaf gradient", w.grad, 576.0)
    check_close("Third intermediate gradient", a.grad, 48.0)


# ============================================================
# 4. Direct backward on a leaf tensor
# ============================================================

def test_leaf_backward():
    print("\n========== 4. Leaf Backward ==========\n")

    x = Tensor(3.0)

    x.backward()
    x.backward()

    check_close("Scalar leaf accumulation", x.grad, 2.0)

    x.backward(5.0)

    check_close("Custom scalar cotangent", x.grad, 7.0)

    X = Tensor(np.random.randn(3, 4))

    G1 = np.random.randn(3, 4)
    G2 = np.random.randn(3, 4)

    X.backward(G1)
    X.backward(G2)

    check_close("Vector leaf accumulation", X.grad, G1 + G2)

    assert x.is_leaf
    assert X.is_leaf
    assert not (X ** 2).is_leaf

    print("[PASS] Leaf identification")


# ============================================================
# 5. Shared computational graph
# ============================================================

def test_shared_graph():
    print("\n========== 5. Shared Computational Graph ==========\n")

    x = Tensor(3.0)

    a = x * x
    b = a * 2
    c = a * 3

    loss = b + c

    loss.backward()

    check_close("Shared intermediate gradient", a.grad, 5.0)
    check_close("Shared leaf gradient", x.grad, 30.0)

    loss.backward()

    check_close("Shared intermediate reset", a.grad, 5.0)
    check_close("Shared leaf accumulation", x.grad, 60.0)

    # Two different losses sharing an intermediate node
    x = Tensor(2.0)

    a = x ** 2

    L1 = a * 3
    L2 = a ** 2

    L1.backward()
    L2.backward()

    # dL1/dx = 6x = 12
    # dL2/dx = 4x^3 = 32
    check_close("Different losses sharing graph", x.grad, 44.0)
    check_close("Shared node gradient reset", a.grad, 8.0)


# ============================================================
# 6. Mini-batch gradient accumulation
# ============================================================

def test_minibatch_accumulation():
    print("\n========== 6. Mini-batch Accumulation ==========\n")

    X_data = np.random.randn(11, 4)
    Y_data = np.random.randn(11, 3)
    W_data = np.random.randn(4, 3)

    # Full-batch gradient
    W_full = Tensor(W_data)

    X_full = Tensor(X_data, requires_grad=False)
    Y_full = Tensor(Y_data, requires_grad=False)

    loss = ((X_full @ W_full - Y_full) ** 2).mean()
    loss.backward()

    # Unequal mini-batches: 4, 4, 3
    W_mini = Tensor(W_data)

    for start in range(0, 11, 4):

        X = Tensor(
            X_data[start:start + 4],
            requires_grad=False
        )

        Y = Tensor(
            Y_data[start:start + 4],
            requires_grad=False
        )

        loss = ((X @ W_mini - Y) ** 2).mean()

        weight = Y.data.size / Y_data.size

        loss.backward(cotangent=weight)

    check_close(
        "Full batch vs accumulated mini-batches",
        W_mini.grad,
        W_full.grad
    )


# ============================================================
# 7. Cotangent memory protection
# ============================================================

def test_cotangent_memory():
    print("\n========== 7. Cotangent Memory Protection ==========\n")

    X = Tensor(np.random.randn(3, 4))
    Y = X ** 2

    G = np.random.randn(3, 4)
    G_original = G.copy()

    Y.backward(G)

    check_close("External cotangent unchanged", G, G_original)

    expected = 2 * X.data * G_original

    check_close("First VJP", X.grad, expected)

    # The cotangent shares memory with the output gradient.
    Y.backward(Y.grad)

    check_close(
        "Cotangent alias protection",
        X.grad,
        2 * expected
    )

    check_close(
        "Output gradient preserved",
        Y.grad,
        G_original
    )

    # Tensor cotangent
    X = Tensor(np.random.randn(3, 4))
    Y = X ** 2

    G_tensor = Tensor(G_original, requires_grad=False)

    Y.backward(G_tensor)

    check_close(
        "Tensor cotangent",
        X.grad,
        2 * X.data * G_original
    )


# ============================================================
# 8. VJP linearity
# ============================================================

def test_vjp_linearity():
    print("\n========== 8. VJP Linearity ==========\n")

    X_data = np.random.randn(4, 5)

    G1 = np.random.randn(4, 5)
    G2 = np.random.randn(4, 5)

    alpha = 2.3
    beta = -0.7

    def compute_vjp(G):
        X = Tensor(X_data)
        Y = X.tanh().softmax(axis=-1)

        Y.backward(G)

        return X.grad.copy()

    left = compute_vjp(alpha * G1 + beta * G2)

    right = (
        alpha * compute_vjp(G1)
        + beta * compute_vjp(G2)
    )

    check_close("VJP linearity", left, right)


# ============================================================
# 9. Adjoint consistency
# ============================================================

def test_adjoint_identity():
    print("\n========== 9. Adjoint Consistency ==========\n")

    X_data = np.random.randn(3, 4)
    W_data = np.random.randn(4, 5)

    H = np.random.randn(3, 4)
    G = np.random.randn(3, 5)

    X = Tensor(X_data)
    W = Tensor(W_data, requires_grad=False)

    Y = (X @ W).tanh()

    Y.backward(G)

    # Analytical JVP
    JVP = (H @ W_data) * (1.0 - Y.data ** 2)

    # Automatic VJP
    VJP = X.grad

    lhs = np.sum(G * JVP)
    rhs = np.sum(VJP * H)

    check_close("Adjoint inner product", lhs, rhs)

    print(f"<G, JH>    = {lhs:.12e}")
    print(f"<J^T G, H> = {rhs:.12e}")


# ============================================================
# 10. Scalarization equivalence
# ============================================================

def test_scalarization():
    print("\n========== 10. Scalarization Equivalence ==========\n")

    X_data = np.random.randn(3, 5)
    G = np.random.randn(3, 5)

    X1 = Tensor(X_data)
    Y1 = X1.softmax(axis=-1)

    Y1.backward(G)

    X2 = Tensor(X_data)
    Y2 = X2.softmax(axis=-1)

    loss = (Y2 * G).sum()
    loss.backward()

    check_close(
        "VJP vs explicit scalarization",
        X1.grad,
        X2.grad
    )

    # Softmax output sums to a constant
    X3 = Tensor(X_data)
    Y3 = X3.softmax(axis=-1)

    Y3.backward(np.ones_like(Y3.data))

    check_close(
        "Softmax all-ones cotangent",
        X3.grad,
        np.zeros_like(X_data)
    )


# ============================================================
# 11. Invalid inputs
# ============================================================

def test_invalid_inputs():
    print("\n========== 11. Invalid Inputs ==========\n")

    X = Tensor(np.random.randn(3, 4))
    Y = X ** 2

    check_exception(
        "Missing cotangent",
        lambda: Y.backward(),
        RuntimeError
    )

    check_exception(
        "Broadcastable shape rejected",
        lambda: Y.backward(np.ones((1, 4))),
        ValueError
    )

    check_exception(
        "Incorrect shape rejected",
        lambda: Y.backward(np.ones((4, 3))),
        ValueError
    )

    check_exception(
        "Scalar cotangent rejected",
        lambda: Y.backward(1.0),
        ValueError
    )

    check_exception(
        "NaN cotangent rejected",
        lambda: Y.backward(np.full((3, 4), np.nan)),
        ValueError
    )

    check_exception(
        "Inf cotangent rejected",
        lambda: Y.backward(np.full((3, 4), np.inf)),
        ValueError
    )

    frozen = Tensor(3.0, requires_grad=False)

    check_exception(
        "Frozen tensor rejected",
        lambda: frozen.backward(),
        RuntimeError
    )

    empty = Tensor(np.empty((0, 3)))

    check_exception(
        "Empty output without cotangent",
        lambda: empty.backward(),
        RuntimeError
    )

    # Invalid calls must not modify existing gradients
    Y.backward(np.ones_like(Y.data))

    original_x_grad = X.grad.copy()
    original_y_grad = Y.grad.copy()

    check_exception(
        "Invalid cotangent after valid backward",
        lambda: Y.backward(np.ones((2, 2))),
        ValueError
    )

    check_close(
        "Leaf gradient unchanged after failure",
        X.grad,
        original_x_grad
    )

    check_close(
        "Output gradient unchanged after failure",
        Y.grad,
        original_y_grad
    )


if __name__ == "__main__":

    print("=" * 70)
    print("Tensor Backward and Custom VJP Tests")
    print("=" * 70)

    test_scalar_backward()
    test_custom_vjp()
    test_gradient_accumulation()
    test_leaf_backward()
    test_shared_graph()
    test_minibatch_accumulation()
    test_cotangent_memory()
    test_vjp_linearity()
    test_adjoint_identity()
    test_scalarization()
    test_invalid_inputs()

    print("\n" + "=" * 70)
    print("ALL BACKWARD AND VJP TESTS PASSED")
    print("=" * 70)