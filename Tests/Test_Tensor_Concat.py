import numpy as np
import torch

from Auto_Diff.Tensor import Tensor


np.random.seed(42)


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

    error = np.max(np.abs(actual - expected)) if actual.size else 0.0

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
# 1. Forward and backward comparison with PyTorch
# ============================================================

def test_torch_comparison():

    print("\n========== 1. PyTorch Comparison ==========\n")

    cases = [
        ([(3,), (5,), (2,)], 0),
        ([(2, 3), (4, 3), (1, 3)], 0),
        ([(3, 2), (3, 4), (3, 5)], 1),
        ([(3, 2), (3, 4), (3, 5)], -1),
        ([(2, 3, 4), (2, 5, 4)], 1),
        ([(2, 3, 4), (2, 3, 6)], -1),
        ([(2, 3, 4, 5), (2, 6, 4, 5)], -3),
        ([(2, 3, 4), (5, 3, 4)], -3),
    ]

    for case_id, (shapes, axis) in enumerate(cases, 1):

        data = [np.random.randn(*shape) for shape in shapes]

        tensors = [Tensor(x) for x in data]

        torch_tensors = [
            torch.tensor(
                x, dtype=torch.float64, requires_grad=True
            )
            for x in data
        ]

        Y = Tensor.concat(tensors, axis=axis)

        Y_t = torch.cat(torch_tensors, dim=axis)

        G = np.random.randn(*Y.data.shape)

        Y.backward(cotangent=G)
        Y_t.backward(torch.tensor(G, dtype=torch.float64))

        check_close(
            f"Case {case_id}: forward, axis={axis}",
            Y.data,
            Y_t.detach().numpy()
        )

        for i, (x, x_t) in enumerate(zip(tensors, torch_tensors)):
            check_close(
                f"Case {case_id}: input {i} gradient",
                x.grad,
                x_t.grad.numpy()
            )


# ============================================================
# 2. Repeated input tensors
# ============================================================

def test_repeated_inputs():

    print("\n========== 2. Repeated Inputs ==========\n")

    X = Tensor(np.random.randn(3, 4))
    Y = Tensor(np.random.randn(3, 2))

    Z = Tensor.concat([X, Y, X], axis=1)

    G = np.random.randn(3, 10)

    Z.backward(G)

    expected_X = G[:, :4] + G[:, 6:]
    expected_Y = G[:, 4:6]

    check_close("Repeated X gradient", X.grad, expected_X)
    check_close("Independent Y gradient", Y.grad, expected_Y)

    assert len(Z._prev) == 2

    print("[PASS] Parent node deduplication")

    # Same tensor repeated three times
    X = Tensor(np.random.randn(2, 3))

    Z = Tensor.concat([X, X, X], axis=0)

    Z.sum().backward()

    check_close(
        "Triple repeated tensor",
        X.grad,
        3 * np.ones_like(X.data)
    )


# ============================================================
# 3. Frozen tensors
# ============================================================

def test_frozen_tensors():

    print("\n========== 3. Frozen Tensors ==========\n")

    X = Tensor(np.random.randn(3, 2))
    Y = Tensor(np.random.randn(3, 4), requires_grad=False)
    Z = Tensor(np.random.randn(3, 5))

    O = Tensor.concat([X, Y, Z], axis=-1)

    assert O.requires_grad

    G = np.random.randn(3, 11)

    O.backward(G)

    check_close("Trainable X gradient", X.grad, G[:, :2])
    check_close("Trainable Z gradient", Z.grad, G[:, 6:])

    assert Y.grad is None

    print("[PASS] Frozen tensor receives no gradient")

    A = Tensor(np.random.randn(2, 3), requires_grad=False)
    B = Tensor(np.random.randn(2, 4), requires_grad=False)

    C = Tensor.concat([A, B], axis=1)

    assert not C.requires_grad
    assert C.grad is None

    print("[PASS] All frozen inputs")

    check_exception(
        "Backward on frozen output",
        lambda: C.backward(np.ones_like(C.data)),
        RuntimeError
    )


# ============================================================
# 4. Single input
# ============================================================

def test_single_input():

    print("\n========== 4. Single Input ==========\n")

    X = Tensor(np.random.randn(2, 3, 4))

    Y = Tensor.concat([X], axis=-1)

    G = np.random.randn(*X.data.shape)

    Y.backward(G)

    check_close("Single input forward", Y.data, X.data)
    check_close("Single input backward", X.grad, G)


# ============================================================
# 5. Empty dimensions
# ============================================================

def test_empty_dimensions():

    print("\n========== 5. Empty Dimensions ==========\n")

    X = Tensor(np.random.randn(3, 2))
    Y = Tensor(np.empty((3, 0)))
    Z = Tensor(np.random.randn(3, 4))

    O = Tensor.concat([X, Y, Z], axis=1)

    G = np.random.randn(3, 6)

    O.backward(G)

    check_close(
        "Empty segment forward",
        O.data,
        np.concatenate([X.data, Z.data], axis=1)
    )

    check_close("First segment gradient", X.grad, G[:, :2])
    check_close("Empty segment gradient", Y.grad, np.empty((3, 0)))
    check_close("Last segment gradient", Z.grad, G[:, 2:])


# ============================================================
# 6. Gradient accumulation
# ============================================================

def test_gradient_accumulation():

    print("\n========== 6. Gradient Accumulation ==========\n")

    X = Tensor(np.random.randn(2, 3))
    Y = Tensor(np.random.randn(2, 4))

    Z = Tensor.concat([X, Y], axis=1)

    G1 = np.random.randn(2, 7)
    G2 = np.random.randn(2, 7)

    Z.backward(G1)
    Z.backward(G2)

    G = G1 + G2

    check_close("Accumulated X gradient", X.grad, G[:, :3])
    check_close("Accumulated Y gradient", Y.grad, G[:, 3:])

    check_close(
        "Intermediate gradient reset",
        Z.grad,
        G2
    )


# ============================================================
# 7. Adjoint consistency
# ============================================================

def test_adjoint_identity():

    print("\n========== 7. Adjoint Consistency ==========\n")

    X = Tensor(np.random.randn(4, 3))
    Y = Tensor(np.random.randn(4, 5))

    Z = Tensor.concat([X, Y], axis=1)

    G = np.random.randn(4, 8)

    Z.backward(G)

    lhs = np.sum(Z.data * G)

    rhs = (
        np.sum(X.data * X.grad)
        + np.sum(Y.data * Y.grad)
    )

    check_close("Adjoint inner product", lhs, rhs)

    print(f"<C(X,Y), G>       = {lhs:.12e}")
    print(f"<(X,Y), C*(G)>    = {rhs:.12e}")


# ============================================================
# 8. Composite computational graph
# ============================================================

def test_composite_graph():

    print("\n========== 8. Composite Graph ==========\n")

    X_data = np.random.randn(2, 3)
    W_data = np.random.randn(9, 4)

    X = Tensor(X_data)
    W = Tensor(W_data)

    A = X ** 2
    B = X.tanh()

    C = Tensor.concat([A, B, X], axis=-1)

    Y = (C @ W).tanh()
    loss = (Y ** 2).mean()

    loss.backward()

    # PyTorch reference
    X_t = torch.tensor(
        X_data, dtype=torch.float64, requires_grad=True
    )
    W_t = torch.tensor(
        W_data, dtype=torch.float64, requires_grad=True
    )

    A_t = X_t ** 2
    B_t = torch.tanh(X_t)

    C_t = torch.cat([A_t, B_t, X_t], dim=-1)

    Y_t = torch.tanh(C_t @ W_t)
    loss_t = (Y_t ** 2).mean()

    loss_t.backward()

    check_close("Composite output", Y.data, Y_t.detach().numpy())
    check_close("Composite loss", loss.data, loss_t.item())
    check_close("Composite X gradient", X.grad, X_t.grad.numpy())
    check_close("Composite W gradient", W.grad, W_t.grad.numpy())


# ============================================================
# 9. Input container protection
# ============================================================

def test_container_protection():

    print("\n========== 9. Container Protection ==========\n")

    X = Tensor(np.random.randn(2, 3))
    Y = Tensor(np.random.randn(2, 4))

    inputs = [X, Y]

    Z = Tensor.concat(inputs, axis=1)

    inputs.clear()

    G = np.random.randn(2, 7)

    Z.backward(G)

    check_close("Container protection X", X.grad, G[:, :3])
    check_close("Container protection Y", Y.grad, G[:, 3:])

    # Generator input
    O = Tensor.concat((t for t in [X, Y]), axis=1)

    check_close(
        "Generator input",
        O.data,
        Z.data
    )

    # NumPy integer axis
    O = Tensor.concat([X, Y], axis=np.int64(1))

    check_close(
        "NumPy integer axis",
        O.data,
        Z.data
    )


# ============================================================
# 10. Invalid inputs
# ============================================================

def test_invalid_inputs():

    print("\n========== 10. Invalid Inputs ==========\n")

    X = Tensor(np.random.randn(2, 3))
    Y = Tensor(np.random.randn(2, 4))

    check_exception(
        "Empty tensor sequence",
        lambda: Tensor.concat([]),
        ValueError
    )

    check_exception(
        "Non-Tensor input",
        lambda: Tensor.concat([X, np.ones((2, 3))]),
        TypeError
    )

    check_exception(
        "Scalar tensor",
        lambda: Tensor.concat([Tensor(3.0)]),
        ValueError
    )

    check_exception(
        "Inconsistent dimensions",
        lambda: Tensor.concat([X, Tensor(np.ones(3))]),
        ValueError
    )

    check_exception(
        "Incompatible shapes",
        lambda: Tensor.concat([X, Y], axis=0),
        ValueError
    )

    for axis in [2, -3, 10, -10]:
        check_exception(
            f"Invalid axis: {axis}",
            lambda axis=axis: Tensor.concat([X, Y], axis=axis),
            ValueError
        )

    for axis in [True, False, 1.5, "1", None, np.bool_(True)]:
        check_exception(
            f"Invalid axis type: {axis!r}",
            lambda axis=axis: Tensor.concat([X, Y], axis=axis),
            TypeError
        )


if __name__ == "__main__":

    print("=" * 70)
    print("Tensor Concat Tests")
    print("=" * 70)

    test_torch_comparison()
    test_repeated_inputs()
    test_frozen_tensors()
    test_single_input()
    test_empty_dimensions()
    test_gradient_accumulation()
    test_adjoint_identity()
    test_composite_graph()
    test_container_protection()
    test_invalid_inputs()

    print("\n" + "=" * 70)
    print("ALL CONCAT TESTS PASSED")
    print("=" * 70)