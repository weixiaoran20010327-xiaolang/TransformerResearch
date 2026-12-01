from Auto_Diff.Tensor import Tensor


class Language_Model_Head:

    def __init__(self, embedding_weight):

        if not isinstance(embedding_weight, Tensor):
            raise TypeError(
                "embedding_weight must be a Tensor."
            )

        if embedding_weight.data.ndim != 2:
            raise ValueError(
                "embedding_weight must have shape "
                "(vocab_size, d_model)."
            )

        vocab_size, d_model = embedding_weight.data.shape

        if vocab_size <= 0 or d_model <= 0:
            raise ValueError(
                "vocab_size and d_model must be positive."
            )

        self.vocab_size = vocab_size
        self.d_model = d_model

        # Share the original embedding Tensor without copying.
        self.embedding_weight = embedding_weight

    def forward(self, inputs):

        inputs = inputs if isinstance(inputs, Tensor) else Tensor(
            inputs, requires_grad=False
        )

        if inputs.data.ndim != 3:
            raise ValueError(
                "Input must have shape (B, T, d_model)."
            )

        if inputs.data.shape[-1] != self.d_model:
            raise ValueError(
                "Input feature dimension must match d_model."
            )

        if inputs.data.shape[0] == 0 or inputs.data.shape[1] == 0:
            raise ValueError(
                "Batch size and sequence length must be positive."
            )

        # Recompute the transpose in each forward pass
        # to preserve the current weights and computation graph.
        return inputs @ self.embedding_weight.transpose()

    def parameters(self):

        return [self.embedding_weight] if (
            self.embedding_weight.requires_grad
        ) else []





if __name__ == "__main__":

    import numpy as np
    import torch

    from Neural_Network.Embedding.Token_Embedding import Token_Embedding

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
            f"{name:<42} "
            f"Max error: {max_error:.3e}  "
            f"Relative error: {relative_error:.3e}"
        )

        assert passed, f"{name} failed."

    def check_exception(name, function, exception_type):

        try:
            function()

        except exception_type:
            print(f"[PASS] {name}")

        else:
            raise AssertionError(
                f"{name}: Expected exception was not raised."
            )

    # --------------------------------------------------
    # Initialize shared embedding and LM Head
    # --------------------------------------------------

    embedding = Token_Embedding(vocab_size, d_model)

    lm_head = Language_Model_Head(embedding.E)

    E = embedding.E

    H_data = np.random.randn(B, T, d_model)
    G = np.random.randn(B, T, vocab_size)

    H = Tensor(H_data, requires_grad=True)

    E_torch = torch.tensor(
        E.data,
        dtype=torch.float64,
        requires_grad=True
    )

    H_torch = torch.tensor(
        H_data,
        dtype=torch.float64,
        requires_grad=True
    )

    print("\n" + "=" * 80)
    print("LANGUAGE MODEL HEAD AND WEIGHT TYING TEST")
    print("=" * 80)

    # --------------------------------------------------
    # Test 1: Forward propagation
    # --------------------------------------------------

    print("\n1. Forward propagation")

    Z = lm_head.forward(H)

    Z_torch = H_torch @ E_torch.T

    assert Z.data.shape == (B, T, vocab_size)

    check(
        "Language Model Head output",
        Z.data,
        Z_torch.detach().numpy()
    )

    # --------------------------------------------------
    # Test 2: Scalar loss
    # --------------------------------------------------

    print("\n2. Scalar loss")

    loss = (
        Z * Tensor(G, requires_grad=False)
    ).sum()

    loss_torch = (
        Z_torch * torch.from_numpy(G)
    ).sum()

    check(
        "Scalar loss",
        loss.data,
        loss_torch.detach().numpy()
    )

    # --------------------------------------------------
    # Test 3: Hidden representation gradient
    # --------------------------------------------------

    print("\n3. Hidden representation gradient")

    loss.backward()
    loss_torch.backward()

    check(
        "Hidden representation gradient",
        H.grad,
        H_torch.grad.numpy()
    )

    check(
        "Analytical hidden gradient",
        H.grad,
        G @ E.data
    )

    # --------------------------------------------------
    # Test 4: Output embedding gradient
    # --------------------------------------------------

    print("\n4. Output embedding gradient")

    check(
        "Embedding gradient against PyTorch",
        E.grad,
        E_torch.grad.numpy()
    )

    H_flat = H_data.reshape(B * T, d_model)
    G_flat = G.reshape(B * T, vocab_size)

    expected_E_grad = G_flat.T @ H_flat

    check(
        "Analytical output embedding gradient",
        E.grad,
        expected_E_grad
    )

    # --------------------------------------------------
    # Test 5: Adjoint consistency
    # --------------------------------------------------

    print("\n5. Adjoint consistency")

    U = np.random.randn(B * T, vocab_size)
    V = np.random.randn(B * T, d_model)

    lhs = np.sum((U @ E.data) * V)

    rhs = np.sum(U * (V @ E.data.T))

    check(
        "Embedding and LM Head adjoint identity",
        lhs,
        rhs
    )

    # --------------------------------------------------
    # Test 6: Shared parameter identity
    # --------------------------------------------------

    print("\n6. Shared parameter identity")

    assert lm_head.embedding_weight is embedding.E

    assert lm_head.parameters()[0] is embedding.E

    assert len(lm_head.parameters()) == 1

    print("[PASS] Both modules share the same Tensor object")

    # --------------------------------------------------
    # Test 7: Weight tying and dual-path gradients
    # --------------------------------------------------

    print("\n7. Weight tying and dual-path gradients")

    indices = np.array([
        [2, 0, 2, 1, 2],
        [4, 2, 0, 4, 1]
    ], dtype=np.int64)

    G_shared = np.random.randn(B, T, vocab_size)

    # Custom autodiff computation graph:
    #
    # E -> Gather -> X -> Tanh -> H -> LM Head -> Z
    # |                                  ^
    # +----------------------------------+

    X_shared = embedding.forward(indices)

    H_shared = X_shared.tanh()

    Z_shared = lm_head.forward(H_shared)

    loss_shared = (
        Z_shared * Tensor(
            G_shared, requires_grad=False
        )
    ).sum()

    loss_shared.backward()

    # PyTorch reference with shared parameters

    E_shared_torch = torch.tensor(
        E.data,
        dtype=torch.float64,
        requires_grad=True
    )

    indices_torch = torch.tensor(
        indices,
        dtype=torch.long
    )

    X_shared_torch = E_shared_torch[indices_torch]

    H_shared_torch = torch.tanh(X_shared_torch)

    Z_shared_torch = H_shared_torch @ E_shared_torch.T

    loss_shared_torch = (
        Z_shared_torch
        * torch.from_numpy(G_shared)
    ).sum()

    loss_shared_torch.backward()

    check(
        "Weight tying forward output",
        Z_shared.data,
        Z_shared_torch.detach().numpy()
    )

    check(
        "Weight tying scalar loss",
        loss_shared.data,
        loss_shared_torch.detach().numpy()
    )

    check(
        "Shared embedding total gradient",
        E.grad,
        E_shared_torch.grad.numpy()
    )

    # --------------------------------------------------
    # Test 8: Analytical decomposition of shared gradient
    # --------------------------------------------------

    print("\n8. Analytical decomposition of shared gradient")

    G_shared_flat = G_shared.reshape(
        B * T, vocab_size
    )

    H_shared_flat = H_shared.data.reshape(
        B * T, d_model
    )

    # Direct output path: dL/dE = G^T H

    grad_output = (
        G_shared_flat.T @ H_shared_flat
    )

    # Indirect input path:
    # dL/dH = G E
    # dL/dX = dL/dH * (1 - tanh(X)^2)

    grad_H = G_shared @ E.data

    grad_X = grad_H * (
        1.0 - H_shared.data ** 2
    )

    grad_input = np.zeros_like(E.data)

    np.add.at(
        grad_input,
        indices,
        grad_X
    )

    expected_total_grad = (
        grad_input + grad_output
    )

    check(
        "Input-path intermediate gradient",
        X_shared.grad,
        grad_X
    )

    check(
        "Output-path intermediate gradient",
        H_shared.grad,
        grad_H
    )

    check(
        "Sum of input and output gradients",
        E.grad,
        expected_total_grad
    )

    print(
        f"Input path gradient norm:  "
        f"{np.linalg.norm(grad_input):.6e}"
    )

    print(
        f"Output path gradient norm: "
        f"{np.linalg.norm(grad_output):.6e}"
    )

    print(
        f"Total gradient norm:       "
        f"{np.linalg.norm(E.grad):.6e}"
    )

    assert np.linalg.norm(grad_input) > 0
    assert np.linalg.norm(grad_output) > 0

    # --------------------------------------------------
    # Test 9: Tokens absent from input
    # --------------------------------------------------

    print("\n9. Tokens absent from input")

    unused_tokens = np.setdiff1d(
        np.arange(vocab_size),
        np.unique(indices)
    )

    check(
        "Unused token input-path gradient",
        grad_input[unused_tokens],
        np.zeros_like(grad_input[unused_tokens])
    )

    check(
        "Unused token total gradient",
        E.grad[unused_tokens],
        grad_output[unused_tokens]
    )

    assert np.linalg.norm(
        E.grad[unused_tokens]
    ) > 0

    print(
        "[PASS] Unused input tokens receive "
        "output-path gradients"
    )

    # --------------------------------------------------
    # Test 10: Shared weight update consistency
    # --------------------------------------------------

    print("\n10. Shared weight update consistency")

    old_E = E.data.copy()

    old_logits = lm_head.forward(H_data).data.copy()

    old_embeddings = embedding.forward(
        indices
    ).data.copy()

    # Simulate an optimizer update in-place

    E.data[...] += 0.1 * np.random.randn(
        vocab_size, d_model
    )

    new_logits = lm_head.forward(H_data).data

    new_embeddings = embedding.forward(indices).data

    check(
        "LM Head uses updated shared weights",
        new_logits,
        H_data @ E.data.T
    )

    check(
        "Token Embedding uses updated shared weights",
        new_embeddings,
        E.data[indices]
    )

    assert not np.allclose(old_logits, new_logits)

    assert not np.allclose(
        old_embeddings, new_embeddings
    )

    assert lm_head.embedding_weight is embedding.E

    # Restore original weights

    E.data[...] = old_E

    check(
        "Restored LM Head output",
        lm_head.forward(H_data).data,
        old_logits
    )

    # --------------------------------------------------
    # Test 11: Parameter deduplication
    # --------------------------------------------------

    print("\n11. Parameter deduplication")

    raw_params = (
        embedding.parameters()
        + lm_head.parameters()
    )

    unique_params = list({
        id(p): p for p in raw_params
    }.values())

    assert len(raw_params) == 2
    assert len(unique_params) == 1
    assert unique_params[0] is E

    parameter_count = sum(
        p.data.size for p in unique_params
    )

    assert parameter_count == vocab_size * d_model

    print(f"[PASS] Raw parameter references: {len(raw_params)}")

    print(f"[PASS] Unique parameter objects: {len(unique_params)}")

    print(f"[PASS] Total parameter count: {parameter_count}")

    # --------------------------------------------------
    # Test 12: Frozen embedding weights
    # --------------------------------------------------

    print("\n12. Frozen embedding weights")

    E_frozen = Tensor(
        E.data.copy(),
        requires_grad=False
    )

    frozen_head = Language_Model_Head(E_frozen)

    H_trainable = Tensor(
        H_data,
        requires_grad=True
    )

    Z_frozen = frozen_head.forward(H_trainable)

    frozen_loss = (
        Z_frozen * Tensor(G, requires_grad=False)
    ).sum()

    frozen_loss.backward()

    assert E_frozen.grad is None

    assert frozen_head.parameters() == []

    check(
        "Hidden gradient with frozen embedding",
        H_trainable.grad,
        G @ E_frozen.data
    )

    print("[PASS] Frozen weights receive no gradients")

    # --------------------------------------------------
    # Test 13: Invalid inputs
    # --------------------------------------------------

    print("\n13. Invalid inputs")

    check_exception(
        "Reject non-Tensor embedding weight",
        lambda: Language_Model_Head(
            np.zeros((vocab_size, d_model))
        ),
        TypeError
    )

    check_exception(
        "Reject one-dimensional embedding weight",
        lambda: Language_Model_Head(
            Tensor(np.zeros(d_model))
        ),
        ValueError
    )

    check_exception(
        "Reject empty vocabulary",
        lambda: Language_Model_Head(
            Tensor(np.zeros((0, d_model)))
        ),
        ValueError
    )

    check_exception(
        "Reject zero embedding dimension",
        lambda: Language_Model_Head(
            Tensor(np.zeros((vocab_size, 0)))
        ),
        ValueError
    )

    check_exception(
        "Reject two-dimensional input",
        lambda: lm_head.forward(
            np.zeros((T, d_model))
        ),
        ValueError
    )

    check_exception(
        "Reject incompatible feature dimension",
        lambda: lm_head.forward(
            np.zeros((B, T, d_model + 1))
        ),
        ValueError
    )

    check_exception(
        "Reject empty batch",
        lambda: lm_head.forward(
            np.zeros((0, T, d_model))
        ),
        ValueError
    )

    check_exception(
        "Reject empty sequence",
        lambda: lm_head.forward(
            np.zeros((B, 0, d_model))
        ),
        ValueError
    )

    # --------------------------------------------------
    # Final summary
    # --------------------------------------------------

    print("\n" + "=" * 80)
    print("ALL LANGUAGE MODEL HEAD TESTS PASSED")
    print("=" * 80)