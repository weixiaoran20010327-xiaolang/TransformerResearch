import numpy as np

from Auto_Diff.Tensor import Tensor

from Neural_Network.Transformer.Transformer_Block import Transformer_Block
from Neural_Network.Normalization.Layer_Normalization import Layer_Normalization

class Transformer_Stack:

    def __init__(self, num_layers, d_model, num_heads, d_k, d_v, d_ff):

        if (
            not isinstance(num_layers, int)
            or isinstance(num_layers, bool)
            or num_layers <= 0
        ):
            raise ValueError("num_layers must be a positive integer.")

        self.num_layers = num_layers
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_k
        self.d_v = d_v
        self.d_ff = d_ff

        self.blocks = [
            Transformer_Block(d_model, num_heads, d_k, d_v, d_ff)
            for _ in range(num_layers)
        ]

        self.LN_final = Layer_Normalization(d_model)

    def forward(self, inputs):

        outputs = inputs if isinstance(inputs, Tensor) else Tensor(inputs, requires_grad=False)

        for block in self.blocks:
            outputs = block.forward(outputs)

        return self.LN_final.forward(outputs)

    def parameters(self):
        params = []

        for block in self.blocks:
            params.extend(block.parameters())

        params.extend(self.LN_final.parameters())

        return params




if __name__ == "__main__":

    import torch
    import torch.nn.functional as F

    np.random.seed(42)
    torch.manual_seed(42)

    B = 2
    T = 5
    num_layers = 4
    d_model = 8
    num_heads = 3
    d_k = 4
    d_v = 6
    d_ff = 32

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
            f"{name:<40} "
            f"Max error: {max_error:.3e}  "
            f"Relative error: {relative_error:.3e}"
        )

        assert passed, f"{name} failed."

    # --------------------------------------------------
    # Initialize custom Transformer Stack
    # --------------------------------------------------

    model = Transformer_Stack(
        num_layers=num_layers,
        d_model=d_model,
        num_heads=num_heads,
        d_k=d_k,
        d_v=d_v,
        d_ff=d_ff
    )

    X_data = np.random.randn(B, T, d_model)
    G = np.random.randn(B, T, d_model)

    X = Tensor(X_data, requires_grad=True)

    params = model.parameters()

    # --------------------------------------------------
    # Construct PyTorch reference parameters
    # --------------------------------------------------

    torch_params = [
        torch.tensor(
            p.data,
            dtype=torch.float64,
            requires_grad=True
        )
        for p in params
    ]

    X_torch = torch.tensor(
        X_data,
        dtype=torch.float64,
        requires_grad=True
    )

    # --------------------------------------------------
    # PyTorch reference Transformer Block
    # --------------------------------------------------

    def torch_transformer_block(x, block_params):

        (
            gamma1, beta1,
            W_Q, W_K, W_V, W_O,
            gamma2, beta2,
            W1, b1, W2, b2
        ) = block_params

        batch_size, seq_len, _ = x.shape

        # Pre-Layer Normalization
        normalized = F.layer_norm(
            x,
            (d_model,),
            gamma1,
            beta1,
            eps=1e-5
        )

        # Query, Key and Value projections
        Q = normalized @ W_Q
        K = normalized @ W_K
        V = normalized @ W_V

        Q = Q.reshape(
            batch_size, seq_len, num_heads, d_k
        ).permute(0, 2, 1, 3)

        K = K.reshape(
            batch_size, seq_len, num_heads, d_k
        ).permute(0, 2, 3, 1)

        V = V.reshape(
            batch_size, seq_len, num_heads, d_v
        ).permute(0, 2, 1, 3)

        # Scaled dot-product attention
        S = (Q @ K) / np.sqrt(d_k)

        mask = torch.triu(
            torch.full(
                (seq_len, seq_len),
                float("-inf"),
                dtype=x.dtype,
                device=x.device
            ),
            diagonal=1
        )

        A = torch.softmax(S + mask, dim=-1)

        Z = A @ V

        Z = Z.permute(0, 2, 1, 3).reshape(
            batch_size,
            seq_len,
            num_heads * d_v
        )

        attention_output = Z @ W_O

        # First residual connection
        residual = x + attention_output

        # Second Pre-Layer Normalization
        normalized = F.layer_norm(
            residual,
            (d_model,),
            gamma2,
            beta2,
            eps=1e-5
        )

        # Position-wise Feed Forward Network
        ffn_output = (
            torch.relu(normalized @ W1 + b1) @ W2 + b2
        )

        # Second residual connection
        return residual + ffn_output

    # --------------------------------------------------
    # PyTorch reference Transformer Stack
    # --------------------------------------------------

    def torch_transformer_stack(x):

        params_per_block = 12

        for i in range(num_layers):

            start = i * params_per_block
            end = start + params_per_block

            x = torch_transformer_block(
                x,
                torch_params[start:end]
            )

        gamma_final, beta_final = torch_params[-2:]

        return F.layer_norm(
            x,
            (d_model,),
            gamma_final,
            beta_final,
            eps=1e-5
        )

    print("\n" + "=" * 80)
    print("TRANSFORMER STACK TEST")
    print("=" * 80)

    # --------------------------------------------------
    # Test 1: Forward propagation
    # --------------------------------------------------

    print("\n1. Forward propagation")

    Y = model.forward(X)
    Y_torch = torch_transformer_stack(X_torch)

    assert Y.data.shape == (B, T, d_model)

    check(
        "Transformer Stack output",
        Y.data,
        Y_torch.detach().numpy()
    )

    # --------------------------------------------------
    # Test 2: Scalar loss
    # --------------------------------------------------

    print("\n2. Scalar loss")

    loss = (
        Y * Tensor(G, requires_grad=False)
    ).sum()

    loss_torch = (
        Y_torch * torch.from_numpy(G)
    ).sum()

    check(
        "Scalar loss",
        loss.data,
        loss_torch.detach().numpy()
    )

    # --------------------------------------------------
    # Test 3: Input gradient
    # --------------------------------------------------

    print("\n3. Input gradient")

    loss.backward()
    loss_torch.backward()

    check(
        "Input gradient",
        X.grad,
        X_torch.grad.numpy()
    )

    # --------------------------------------------------
    # Test 4: All Transformer Block gradients
    # --------------------------------------------------

    print("\n4. Transformer Block parameter gradients")

    param_names = [
        "LN1.gamma",
        "LN1.beta",
        "MHA.W_Q",
        "MHA.W_K",
        "MHA.W_V",
        "MHA.W_O",
        "LN2.gamma",
        "LN2.beta",
        "FFN.W1",
        "FFN.b1",
        "FFN.W2",
        "FFN.b2"
    ]

    for layer in range(num_layers):

        print(f"\n--- Transformer Block {layer + 1} ---")

        for j, name in enumerate(param_names):

            index = layer * 12 + j

            check(
                f"Block {layer + 1}: {name}",
                params[index].grad,
                torch_params[index].grad.numpy()
            )

    # --------------------------------------------------
    # Test 5: Final LayerNorm gradients
    # --------------------------------------------------

    print("\n5. Final LayerNorm gradients")

    check(
        "Final LN gamma gradient",
        params[-2].grad,
        torch_params[-2].grad.numpy()
    )

    check(
        "Final LN beta gradient",
        params[-1].grad,
        torch_params[-1].grad.numpy()
    )

    # --------------------------------------------------
    # Test 6: Causality
    # --------------------------------------------------

    print("\n6. Multi-layer causality")

    split = 3

    X_modified = X_data.copy()

    X_modified[:, split:, :] += (
        10.0 * np.random.randn(
            B, T - split, d_model
        )
    )

    Y_original = model.forward(X_data).data
    Y_modified = model.forward(X_modified).data

    check(
        "Past outputs remain unchanged",
        Y_modified[:, :split, :],
        Y_original[:, :split, :]
    )

    future_change = np.max(
        np.abs(
            Y_modified[:, split:, :]
            - Y_original[:, split:, :]
        )
    )

    assert future_change > 1e-8

    print(
        f"[PASS] Future output change: "
        f"{future_change:.3e}"
    )

    # --------------------------------------------------
    # Test 7: Batch independence
    # --------------------------------------------------

    print("\n7. Batch independence")

    X_modified = X_data.copy()

    X_modified[1] += (
        10.0 * np.random.randn(T, d_model)
    )

    Y_modified = model.forward(X_modified).data

    check(
        "First batch remains unchanged",
        Y_modified[0],
        Y_original[0]
    )

    # --------------------------------------------------
    # Test 8: Final normalization
    # --------------------------------------------------

    print("\n8. Final normalization")

    output_mean = Y_original.mean(axis=-1)

    check(
        "Final output feature mean",
        output_mean,
        np.zeros((B, T))
    )

    # Compute the residual stream before final LN
    residual_stream = Tensor(
        X_data,
        requires_grad=False
    )

    for block in model.blocks:
        residual_stream = block.forward(residual_stream)

    residual_var = residual_stream.data.var(axis=-1)

    expected_var = (
        residual_var
        / (residual_var + model.LN_final.eps)
    )

    check(
        "Final output feature variance",
        Y_original.var(axis=-1),
        expected_var
    )

    # --------------------------------------------------
    # Test 9: Parameter independence
    # --------------------------------------------------

    print("\n9. Parameter independence")

    assert len(model.blocks) == num_layers

    assert len({
        id(block) for block in model.blocks
    }) == num_layers

    assert len({
        id(p) for p in params
    }) == len(params)

    assert all(
        isinstance(p, Tensor) and p.requires_grad
        for p in params
    )

    print("[PASS] Independent Transformer Blocks")
    print("[PASS] No duplicated parameter objects")
    print("[PASS] All parameters are trainable Tensors")

    # --------------------------------------------------
    # Test 10: Parameter count
    # --------------------------------------------------

    print("\n10. Parameter count")

    expected_block_count = (
        2 * d_model * num_heads * d_k
        + 2 * d_model * num_heads * d_v
        + 2 * d_model * d_ff
        + d_ff
        + d_model
        + 4 * d_model
    )

    expected_total_count = (
        num_layers * expected_block_count
        + 2 * d_model
    )

    actual_total_count = sum(
        p.data.size for p in params
    )

    assert actual_total_count == expected_total_count
    assert len(params) == num_layers * 12 + 2

    print(
        f"[PASS] Parameters per block: "
        f"{expected_block_count}"
    )

    print(
        f"[PASS] Total parameter count: "
        f"{actual_total_count}"
    )

    print(
        f"[PASS] Trainable Tensor objects: "
        f"{len(params)}"
    )

    # --------------------------------------------------
    # Test 11: Invalid layer counts
    # --------------------------------------------------

    print("\n11. Invalid layer counts")

    for invalid in [0, -1, 2.5, True]:

        try:

            Transformer_Stack(
                invalid,
                d_model,
                num_heads,
                d_k,
                d_v,
                d_ff
            )

        except ValueError:

            print(
                f"[PASS] Rejected num_layers = {invalid}"
            )

        else:

            raise AssertionError(
                f"Invalid num_layers accepted: {invalid}"
            )

    # --------------------------------------------------
    # Final summary
    # --------------------------------------------------

    print("\n" + "=" * 80)
    print("ALL TRANSFORMER STACK TESTS PASSED")
    print("=" * 80)