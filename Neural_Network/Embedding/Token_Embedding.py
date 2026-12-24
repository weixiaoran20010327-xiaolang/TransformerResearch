import numpy as np

from Auto_Diff.Tensor import Tensor

class Token_Embedding:

    def __init__(self, vocab_size, d_model, std=0.02):
        
        if not isinstance(vocab_size, int) or isinstance(vocab_size, bool) or vocab_size <= 0:
            raise ValueError("vocab_size must be a positive integer.")

        if not isinstance(d_model, int) or isinstance(d_model, bool) or d_model <= 0:
            raise ValueError("d_model must be a positive integer.")

        if not np.isfinite(std) or std <= 0:
            raise ValueError("std must be finite and positive.")
        
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.std = std

        self.E = Tensor(
            np.random.randn(vocab_size, d_model) * std,
            requires_grad=True
        )

    def forward(self, indices):
        return self.E.gather(indices)

    def parameters(self):
        return [self.E]


if __name__ == "__main__":

    import torch

    np.random.seed(42)
    torch.manual_seed(42)

    B = 2
    T = 5
    vocab_size = 8
    d_model = 4

    atol = 1e-10
    rtol = 1e-8

    # --------------------------------------------------
    # Test utilities
    # --------------------------------------------------

    def check(name, actual, expected):
        actual = np.asarray(actual)
        expected = np.asarray(expected)

        assert actual.shape == expected.shape, (
            f"{name}: Shape mismatch."
        )

        assert np.all(np.isfinite(actual)), (
            f"{name}: Non-finite values detected."
        )

        max_error = np.max(np.abs(actual - expected))

        relative_error = (
            np.linalg.norm(actual - expected)
            / max(np.linalg.norm(expected), 1e-15)
        )

        passed = np.allclose(
            actual, expected, atol=atol, rtol=rtol
        )

        print(
            f"[{'PASS' if passed else 'FAIL'}] "
            f"{name:<35} "
            f"Max error: {max_error:.3e}  "
            f"Relative error: {relative_error:.3e}"
        )

        assert passed, f"{name} failed."

    def check_exception(name, func, expected_exception):
        try:
            func()
        except expected_exception:
            print(f"[PASS] {name}")
        else:
            raise AssertionError(
                f"{name}: Expected exception was not raised."
            )

    # --------------------------------------------------
    # Initialize models
    # --------------------------------------------------

    model = Token_Embedding(
        vocab_size=vocab_size,
        d_model=d_model
    )

    torch_model = torch.nn.Embedding(
        vocab_size,
        d_model
    ).double()

    # Synchronize parameters
    with torch.no_grad():
        torch_model.weight.copy_(
            torch.from_numpy(model.E.data)
        )

    # Repeated and unused token IDs are intentional
    indices = np.array([
        [2, 0, 2, 1, 2],
        [4, 2, 0, 4, 1]
    ], dtype=np.int64)

    torch_indices = torch.tensor(
        indices,
        dtype=torch.long
    )

    # Random upstream gradient
    G = np.random.randn(B, T, d_model)

    print("\n" + "=" * 70)
    print("TOKEN EMBEDDING TEST")
    print("=" * 70)

    # --------------------------------------------------
    # Test 1: Forward propagation
    # --------------------------------------------------

    print("\n1. Forward propagation")

    X = model.forward(indices)
    X_torch = torch_model(torch_indices)

    assert X.data.shape == (B, T, d_model)

    check(
        "Forward output",
        X.data,
        X_torch.detach().numpy()
    )

    # --------------------------------------------------
    # Test 2: Backward propagation
    # --------------------------------------------------

    print("\n2. Backward propagation")

    loss = (X * Tensor(
        G, requires_grad=False
    )).sum()

    loss_torch = (
        X_torch * torch.from_numpy(G)
    ).sum()

    loss.backward()
    loss_torch.backward()

    check(
        "Loss",
        loss.data,
        loss_torch.detach().numpy()
    )

    check(
        "Embedding gradient",
        model.E.grad,
        torch_model.weight.grad.numpy()
    )

    # --------------------------------------------------
    # Test 3: Repeated token IDs
    # --------------------------------------------------

    print("\n3. Repeated token IDs")

    token_id = 2

    expected_grad = G[
        indices == token_id
    ].sum(axis=0)

    check(
        "Repeated token gradient",
        model.E.grad[token_id],
        expected_grad
    )

    print(
        f"Token {token_id} appears "
        f"{np.sum(indices == token_id)} times."
    )

    # --------------------------------------------------
    # Test 4: Unused token IDs
    # --------------------------------------------------

    print("\n4. Unused token IDs")

    unused_ids = np.setdiff1d(
        np.arange(vocab_size),
        np.unique(indices)
    )

    check(
        "Unused token gradients",
        model.E.grad[unused_ids],
        np.zeros((len(unused_ids), d_model))
    )

    print(f"Unused token IDs: {unused_ids}")

    # --------------------------------------------------
    # Test 5: Explicit one-hot matrix formulation
    # --------------------------------------------------

    print("\n5. One-hot matrix formulation")

    N = B * T

    P = np.eye(vocab_size)[indices.reshape(-1)]

    X_matrix = P @ model.E.data

    grad_matrix = P.T @ G.reshape(N, d_model)

    check(
        "Gather vs. P @ E",
        X.data.reshape(N, d_model),
        X_matrix
    )

    check(
        "Scatter-add vs. P.T @ G",
        model.E.grad,
        grad_matrix
    )

    # --------------------------------------------------
    # Test 6: Adjoint consistency
    # --------------------------------------------------

    print("\n6. Adjoint consistency")

    lhs = np.sum(X.data * G)

    rhs = np.sum(
        model.E.data * model.E.grad
    )

    check(
        "Adjoint inner product",
        lhs,
        rhs
    )

    print(f"<Gather(E), G>     = {lhs:.15e}")
    print(f"<E, ScatterAdd(G)> = {rhs:.15e}")
    print(f"Adjoint error      = {abs(lhs - rhs):.3e}")

    # --------------------------------------------------
    # Test 7: Index mutation protection
    # --------------------------------------------------

    print("\n7. Index mutation protection")

    mutable_indices = indices.copy()

    original_indices = mutable_indices.copy()

    X_mutation = model.forward(mutable_indices)

    # Modify indices after forward propagation
    mutable_indices[:] = 7

    mutation_loss = (
        X_mutation * Tensor(G, requires_grad=False)
    ).sum()

    model.E.grad.fill(0.0)
    mutation_loss.backward()

    expected_mutation_grad = np.zeros_like(
        model.E.data
    )

    np.add.at(
        expected_mutation_grad,
        original_indices,
        G
    )

    check(
        "Index mutation protection",
        model.E.grad,
        expected_mutation_grad
    )

    # --------------------------------------------------
    # Test 8: Gradient accumulation across branches
    # --------------------------------------------------

    print("\n8. Gradient accumulation across branches")

    indices1 = np.array([[0, 2, 2]])
    indices2 = np.array([[2, 4, 0]])

    G1 = np.random.randn(1, 3, d_model)
    G2 = np.random.randn(1, 3, d_model)

    X1 = model.forward(indices1)
    X2 = model.forward(indices2)

    loss1 = (
        X1 * Tensor(G1, requires_grad=False)
    ).sum()

    loss2 = (
        X2 * Tensor(G2, requires_grad=False)
    ).sum()

    total_loss = loss1 + loss2

    model.E.grad.fill(0.0)
    total_loss.backward()

    expected_branch_grad = np.zeros_like(
        model.E.data
    )

    np.add.at(expected_branch_grad, indices1, G1)
    np.add.at(expected_branch_grad, indices2, G2)

    check(
        "Multi-branch gradient accumulation",
        model.E.grad,
        expected_branch_grad
    )

    # --------------------------------------------------
    # Test 9: Non-trainable tensor
    # --------------------------------------------------

    print("\n9. Non-trainable tensor")

    frozen_E = Tensor(
        model.E.data,
        requires_grad=False
    )

    frozen_X = frozen_E.gather(indices)

    assert not frozen_X.requires_grad
    assert frozen_X.grad is None

    check(
        "Frozen embedding forward",
        frozen_X.data,
        model.E.data[indices]
    )

    print("[PASS] requires_grad inheritance")

    # --------------------------------------------------
    # Test 10: Invalid inputs
    # --------------------------------------------------

    print("\n10. Invalid inputs")

    check_exception(
        "Negative token ID",
        lambda: model.forward(
            np.array([[0, -1, 2]])
        ),
        IndexError
    )

    check_exception(
        "Out-of-range token ID",
        lambda: model.forward(
            np.array([[0, vocab_size, 2]])
        ),
        IndexError
    )

    check_exception(
        "Floating-point token IDs",
        lambda: model.forward(
            np.array([[0.0, 1.0, 2.0]])
        ),
        TypeError
    )

    check_exception(
        "Boolean token IDs",
        lambda: model.forward(
            np.array([[True, False]])
        ),
        TypeError
    )

    check_exception(
        "Invalid index dimensions",
        lambda: model.forward(
            np.array([0, 1, 2])
        ),
        ValueError
    )

    check_exception(
        "Invalid source tensor dimensions",
        lambda: Tensor(
            np.zeros((2, 3, 4))
        ).gather(indices),
        ValueError
    )

    # --------------------------------------------------
    # Test 11: Parameter registration
    # --------------------------------------------------

    print("\n11. Parameter registration")

    params = model.parameters()

    assert len(params) == 1
    assert params[0] is model.E
    assert params[0].requires_grad

    actual_count = sum(
        p.data.size for p in params
    )

    expected_count = vocab_size * d_model

    assert actual_count == expected_count

    print("[PASS] Parameter registration")
    print(f"[PASS] Parameter count: {actual_count}")

    # --------------------------------------------------
    # Final summary
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("ALL TOKEN EMBEDDING TESTS PASSED")
    print("=" * 70)