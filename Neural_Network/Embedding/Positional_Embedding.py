import numpy as np

from Auto_Diff.Tensor import Tensor

class Positional_Embedding:

    def __init__(self, max_seq_len, d_model, std=0.02):

        if not isinstance(max_seq_len, int) or isinstance(max_seq_len, bool) or max_seq_len <= 0:
            raise ValueError("max_seq_len must be a positive integer.")

        if not isinstance(d_model, int) or isinstance(d_model, bool) or d_model <= 0:
            raise ValueError("d_model must be a positive integer.")

        if not np.isfinite(std) or std <= 0:
            raise ValueError("std must be finite and positive.")
        
        self.max_seq_len = max_seq_len
        self.d_model = d_model
        self.std = std

        self.R = Tensor(
            np.random.randn(max_seq_len, d_model) * std,
            requires_grad=True
        )

    def forward(self, seq_len):
        
        if not isinstance(seq_len, int) or isinstance(seq_len, bool):
            raise TypeError("seq_len must be an integer.")

        if not 1 <= seq_len <= self.max_seq_len:
            raise ValueError(
                "seq_len must be between 1 and max_seq_len."
            )

        indices = np.arange(seq_len, dtype=np.int64)
        indices = indices.reshape(1, seq_len)
        return self.R.gather(indices)

    def parameters(self):
        return [self.R]



if __name__ == "__main__":

    import torch
    from Neural_Network.Embedding.Token_Embedding import Token_Embedding

    np.random.seed(42)
    torch.manual_seed(42)

    B = 3
    T = 5
    vocab_size = 8
    max_seq_len = 10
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
            f"{name:<38} "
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

    token_embedding = Token_Embedding(
        vocab_size=vocab_size,
        d_model=d_model
    )

    positional_embedding = Positional_Embedding(
        max_seq_len=max_seq_len,
        d_model=d_model
    )

    torch_token_embedding = torch.nn.Embedding(
        vocab_size, d_model
    ).double()

    torch_positional_embedding = torch.nn.Embedding(
        max_seq_len, d_model
    ).double()

    # Synchronize parameters
    with torch.no_grad():

        torch_token_embedding.weight.copy_(
            torch.from_numpy(token_embedding.E.data)
        )

        torch_positional_embedding.weight.copy_(
            torch.from_numpy(positional_embedding.R.data)
        )

    token_ids = np.array([
        [2, 0, 2, 1, 2],
        [4, 2, 0, 4, 1],
        [1, 3, 2, 0, 3]
    ], dtype=np.int64)

    position_ids = np.arange(
        T, dtype=np.int64
    ).reshape(1, T)

    G = np.random.randn(B, T, d_model)

    print("\n" + "=" * 80)
    print("POSITIONAL EMBEDDING TEST")
    print("=" * 80)

    # --------------------------------------------------
    # Test 1: Positional embedding forward
    # --------------------------------------------------

    print("\n1. Positional embedding forward")

    R = positional_embedding.forward(T)

    R_torch = torch_positional_embedding(
        torch.from_numpy(position_ids)
    )

    assert R.data.shape == (1, T, d_model)

    check(
        "Positional embedding output",
        R.data,
        R_torch.detach().numpy()
    )

    check(
        "Direct positional matrix lookup",
        R.data,
        positional_embedding.R.data[:T][None, :, :]
    )

    # --------------------------------------------------
    # Test 2: Standalone backward propagation
    # --------------------------------------------------

    print("\n2. Standalone backward propagation")

    H = np.random.randn(1, T, d_model)

    positional_loss = (
        R * Tensor(H, requires_grad=False)
    ).sum()

    positional_loss_torch = (
        R_torch * torch.from_numpy(H)
    ).sum()

    positional_loss.backward()
    positional_loss_torch.backward()

    check(
        "Standalone positional gradient",
        positional_embedding.R.grad,
        torch_positional_embedding.weight.grad.numpy()
    )

    # --------------------------------------------------
    # Test 3: Combined input representation
    # --------------------------------------------------

    print("\n3. Combined input representation")

    E = token_embedding.forward(token_ids)
    R = positional_embedding.forward(T)

    X = E + R

    E_torch = torch_token_embedding(
        torch.from_numpy(token_ids)
    )

    R_torch = torch_positional_embedding(
        torch.from_numpy(position_ids)
    )

    X_torch = E_torch + R_torch

    assert X.data.shape == (B, T, d_model)

    check(
        "Token + positional embedding",
        X.data,
        X_torch.detach().numpy()
    )

    # --------------------------------------------------
    # Test 4: Combined backward propagation
    # --------------------------------------------------

    print("\n4. Combined backward propagation")

    positional_embedding.R.grad.fill(0.0)
    torch_token_embedding.zero_grad()
    torch_positional_embedding.zero_grad()

    loss = (
        X * Tensor(G, requires_grad=False)
    ).sum()

    loss_torch = (
        X_torch * torch.from_numpy(G)
    ).sum()

    loss.backward()
    loss_torch.backward()

    check(
        "Combined loss",
        loss.data,
        loss_torch.detach().numpy()
    )

    check(
        "Token embedding gradient",
        token_embedding.E.grad,
        torch_token_embedding.weight.grad.numpy()
    )

    check(
        "Positional embedding gradient",
        positional_embedding.R.grad,
        torch_positional_embedding.weight.grad.numpy()
    )

    # --------------------------------------------------
    # Test 5: Broadcasting gradient accumulation
    # --------------------------------------------------

    print("\n5. Broadcasting gradient accumulation")

    expected_position_grad = np.zeros_like(
        positional_embedding.R.data
    )

    expected_position_grad[:T] = G.sum(axis=0)

    check(
        "Batch gradient accumulation",
        positional_embedding.R.grad,
        expected_position_grad
    )

    check(
        "Intermediate broadcast gradient",
        R.grad,
        G.sum(axis=0, keepdims=True)
    )

    check(
        "Token embedding upstream gradient",
        E.grad,
        G
    )

    # --------------------------------------------------
    # Test 6: Unused positional parameters
    # --------------------------------------------------

    print("\n6. Unused positional parameters")

    check(
        "Unused positional gradients",
        positional_embedding.R.grad[T:],
        np.zeros((max_seq_len - T, d_model))
    )

    # --------------------------------------------------
    # Test 7: Adjoint consistency
    # --------------------------------------------------

    print("\n7. Adjoint consistency")

    # The positional operator consists of:
    # 1. Gathering the first T positions
    # 2. Broadcasting across the batch dimension

    R_broadcast = np.broadcast_to(
        R.data, (B, T, d_model)
    )

    lhs = np.sum(R_broadcast * G)

    rhs = np.sum(
        positional_embedding.R.data
        * positional_embedding.R.grad
    )

    check(
        "Positional adjoint consistency",
        lhs,
        rhs
    )

    print(f"<F(R), G>  = {lhs:.15e}")
    print(f"<R, F*(G)> = {rhs:.15e}")
    print(f"Adjoint error = {abs(lhs - rhs):.3e}")

    # --------------------------------------------------
    # Test 8: Same token at different positions
    # --------------------------------------------------

    print("\n8. Same token at different positions")

    repeated_ids = np.full(
        (B, T), 2, dtype=np.int64
    )

    repeated_E = token_embedding.forward(repeated_ids)
    repeated_R = positional_embedding.forward(T)

    repeated_X = repeated_E + repeated_R

    # Identical tokens have identical token embeddings
    check(
        "Identical token representations",
        repeated_E.data[:, 0, :],
        repeated_E.data[:, 1, :]
    )

    # Differences in combined representations should
    # come entirely from positional embeddings
    expected_difference = np.broadcast_to(
        positional_embedding.R.data[0]
        - positional_embedding.R.data[1],
        (B, d_model)
    )

    actual_difference = (
        repeated_X.data[:, 0, :]
        - repeated_X.data[:, 1, :]
    )

    check(
        "Position-dependent representations",
        actual_difference,
        expected_difference
    )

    assert not np.allclose(
        repeated_X.data[:, 0, :],
        repeated_X.data[:, 1, :]
    )

    print("[PASS] Identical tokens distinguishable by position")

    # --------------------------------------------------
    # Test 9: Sequence length boundaries
    # --------------------------------------------------

    print("\n9. Sequence length boundaries")

    R_min = positional_embedding.forward(1)

    assert R_min.data.shape == (1, 1, d_model)

    check(
        "Minimum sequence length",
        R_min.data,
        positional_embedding.R.data[:1][None, :, :]
    )

    R_max = positional_embedding.forward(max_seq_len)

    assert R_max.data.shape == (
        1, max_seq_len, d_model
    )

    check(
        "Maximum sequence length",
        R_max.data,
        positional_embedding.R.data[None, :, :]
    )

    # --------------------------------------------------
    # Test 10: Invalid sequence lengths
    # --------------------------------------------------

    print("\n10. Invalid sequence lengths")

    check_exception(
        "Zero sequence length",
        lambda: positional_embedding.forward(0),
        ValueError
    )

    check_exception(
        "Negative sequence length",
        lambda: positional_embedding.forward(-1),
        ValueError
    )

    check_exception(
        "Sequence length exceeds maximum",
        lambda: positional_embedding.forward(max_seq_len + 1),
        ValueError
    )

    check_exception(
        "Floating-point sequence length",
        lambda: positional_embedding.forward(3.5),
        TypeError
    )

    check_exception(
        "Boolean sequence length",
        lambda: positional_embedding.forward(True),
        TypeError
    )

    # --------------------------------------------------
    # Test 11: Invalid constructor arguments
    # --------------------------------------------------

    print("\n11. Invalid constructor arguments")

    check_exception(
        "Invalid maximum sequence length",
        lambda: Positional_Embedding(0, d_model),
        ValueError
    )

    check_exception(
        "Invalid model dimension",
        lambda: Positional_Embedding(max_seq_len, 0),
        ValueError
    )

    check_exception(
        "Negative initialization std",
        lambda: Positional_Embedding(
            max_seq_len, d_model, std=-0.02
        ),
        ValueError
    )

    check_exception(
        "Non-finite initialization std",
        lambda: Positional_Embedding(
            max_seq_len, d_model, std=np.nan
        ),
        ValueError
    )

    # --------------------------------------------------
    # Test 12: Parameter registration
    # --------------------------------------------------

    print("\n12. Parameter registration")

    params = positional_embedding.parameters()

    assert len(params) == 1
    assert params[0] is positional_embedding.R
    assert params[0].requires_grad

    position_count = sum(
        p.data.size for p in params
    )

    total_count = sum(
        p.data.size
        for p in token_embedding.parameters() + params
    )

    assert position_count == max_seq_len * d_model

    assert total_count == (
        vocab_size + max_seq_len
    ) * d_model

    print("[PASS] Parameter registration")
    print(f"[PASS] Positional parameter count: {position_count}")
    print(f"[PASS] Total embedding parameter count: {total_count}")

    # --------------------------------------------------
    # Final summary
    # --------------------------------------------------

    print("\n" + "=" * 80)
    print("ALL POSITIONAL EMBEDDING TESTS PASSED")
    print("=" * 80)