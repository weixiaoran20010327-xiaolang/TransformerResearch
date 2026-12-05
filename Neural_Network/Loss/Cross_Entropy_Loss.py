import numpy as np
from Auto_Diff.Tensor import Tensor

class Cross_Entropy_Loss:

    def forward(self, logits, targets):

        logits = (
            logits if isinstance(logits, Tensor)
            else Tensor(logits, requires_grad=False)
        )

        targets = np.asarray(targets)

        if logits.data.ndim != 3:
            raise ValueError("logits must have shape (B, T, M).")

        B, T, M = logits.data.shape

        if B <= 0 or T <= 0 or M <= 0:
            raise ValueError(
                "Batch size, sequence length and vocabulary size "
                "must be positive."
            )

        if targets.shape != (B, T):
            raise ValueError("targets must have shape (B, T).")

        if not np.issubdtype(targets.dtype, np.integer):
            raise TypeError("targets must contain integers.")

        if np.any(targets < 0) or np.any(targets >= M):
            raise IndexError("Target indices are out of bounds.")

        shifted_logits = logits.data - logits.data.max(axis=-1, keepdims=True)

        target_indices = (np.arange(B)[:, None], np.arange(T), targets)
        target_logits = shifted_logits[target_indices]

        exp_logits = np.exp(shifted_logits, out=shifted_logits)
        partition = exp_logits.sum(axis=-1, keepdims=True)
        loss = (np.log(partition[..., 0]) - target_logits).mean()

        out = Tensor(loss, (logits,), _op="cross_entropy", requires_grad=logits.requires_grad)
        if logits.requires_grad:
            exp_logits /= partition
            exp_logits[target_indices] -= 1.0

            local_grad = exp_logits

            def _backward():
                logits.grad += local_grad * (out.grad / targets.size)

            out._backward = _backward

        return out





if __name__ == "__main__":

    import torch
    import torch.nn.functional as F

    np.random.seed(42)
    torch.manual_seed(42)

    ATOL = 1e-10
    RTOL = 1e-8

    B, T, M = 2, 5, 7

    criterion = Cross_Entropy_Loss()

    logits_data = np.random.randn(B, T, M)
    targets = np.random.randint(0, M, size=(B, T))

    def check(name, actual, expected):

        actual = np.asarray(actual)
        expected = np.asarray(expected)

        assert actual.shape == expected.shape, (
            f"{name}: shape mismatch "
            f"{actual.shape} != {expected.shape}"
        )

        max_error = np.max(np.abs(actual - expected))

        np.testing.assert_allclose(
            actual,
            expected,
            atol=ATOL,
            rtol=RTOL
        )

        print(f"[PASS] {name:<40} error = {max_error:.3e}")

    def torch_reference(data, labels):

        x = torch.tensor(
            data,
            dtype=torch.float64,
            requires_grad=True
        )

        y = torch.tensor(labels, dtype=torch.long)

        loss = F.cross_entropy(
            x.reshape(-1, data.shape[-1]),
            y.reshape(-1),
            reduction="mean"
        )

        loss.backward()

        return loss.item(), x.grad.detach().numpy()

    print("=" * 72)
    print("Cross-Entropy Loss Tests")
    print("=" * 72)

    # =====================================================
    # 01-02. Forward and Backward
    # =====================================================

    x = Tensor(logits_data, requires_grad=True)

    loss = criterion.forward(x, targets)
    loss.backward()

    ref_loss, ref_grad = torch_reference(
        logits_data, targets
    )

    check("01. Forward", loss.data, ref_loss)
    check("02. Backward", x.grad, ref_grad)

    # =====================================================
    # 03. Extreme Logits
    # =====================================================

    extreme_data = logits_data * 1000.0

    x_extreme = Tensor(
        extreme_data, requires_grad=True
    )

    loss_extreme = criterion.forward(
        x_extreme, targets
    )

    loss_extreme.backward()

    assert np.isfinite(loss_extreme.data).all()
    assert np.isfinite(x_extreme.grad).all()

    ref_loss_extreme, ref_grad_extreme = torch_reference(
        extreme_data, targets
    )

    check(
        "03a. Extreme logits forward",
        loss_extreme.data,
        ref_loss_extreme
    )

    check(
        "03b. Extreme logits backward",
        x_extreme.grad,
        ref_grad_extreme
    )

    # =====================================================
    # 04. Shift Invariance
    # =====================================================

    shifts = np.random.randn(B, T, 1) * 100.0

    x_shifted = Tensor(
        logits_data + shifts,
        requires_grad=True
    )

    loss_shifted = criterion.forward(
        x_shifted, targets
    )

    loss_shifted.backward()

    check(
        "04a. Shift invariance forward",
        loss_shifted.data,
        loss.data
    )

    check(
        "04b. Shift invariance backward",
        x_shifted.grad,
        x.grad
    )

    # =====================================================
    # 05. Gradient Sum
    # =====================================================

    check(
        "05. Gradient orthogonal to ones",
        x.grad.sum(axis=-1),
        np.zeros((B, T))
    )

    # =====================================================
    # 06. Uniform Logits
    # =====================================================

    uniform_data = np.zeros((B, T, M))

    x_uniform = Tensor(
        uniform_data, requires_grad=True
    )

    loss_uniform = criterion.forward(
        x_uniform, targets
    )

    loss_uniform.backward()

    expected_grad = np.full(
        (B, T, M), 1.0 / M
    )

    expected_grad[
        np.arange(B)[:, None],
        np.arange(T),
        targets
    ] -= 1.0

    expected_grad /= B * T

    check(
        "06a. Uniform logits forward",
        loss_uniform.data,
        np.log(M)
    )

    check(
        "06b. Uniform logits backward",
        x_uniform.grad,
        expected_grad
    )

    # =====================================================
    # 07. Upstream Gradient
    # =====================================================

    x_upstream = Tensor(
        logits_data, requires_grad=True
    )

    scale = -3.7

    loss_upstream = criterion.forward(
        x_upstream, targets
    )

    objective = loss_upstream * scale
    objective.backward()

    check(
        "07. Upstream gradient",
        x_upstream.grad,
        scale * ref_grad
    )

    # =====================================================
    # 08. Multiple Branches
    # =====================================================

    targets_2 = np.random.randint(
        0, M, size=(B, T)
    )

    x_shared = Tensor(
        logits_data, requires_grad=True
    )

    loss_1 = criterion.forward(
        x_shared, targets
    )

    loss_2 = criterion.forward(
        x_shared, targets_2
    )

    total_loss = loss_1 + loss_2 * 2.0
    total_loss.backward()

    ref_loss_2, ref_grad_2 = torch_reference(
        logits_data, targets_2
    )

    check(
        "08a. Multiple branches forward",
        total_loss.data,
        ref_loss + 2.0 * ref_loss_2
    )

    check(
        "08b. Multiple branches backward",
        x_shared.grad,
        ref_grad + 2.0 * ref_grad_2
    )

    # =====================================================
    # 09. Input Integrity
    # =====================================================

    x_integrity = Tensor(
        logits_data, requires_grad=True
    )

    original_data = x_integrity.data.copy()
    original_targets = targets.copy()

    loss_integrity = criterion.forward(
        x_integrity, targets
    )

    loss_integrity.backward()

    np.testing.assert_array_equal(
        x_integrity.data,
        original_data
    )

    np.testing.assert_array_equal(
        targets,
        original_targets
    )

    print("[PASS] 09. Input integrity")

    # =====================================================
    # 10. Frozen Tensor
    # =====================================================

    x_frozen = Tensor(
        logits_data, requires_grad=False
    )

    loss_frozen = criterion.forward(
        x_frozen, targets
    )

    assert loss_frozen.requires_grad is False
    assert x_frozen.grad is None
    assert loss_frozen.grad is None

    check(
        "10a. Frozen tensor forward",
        loss_frozen.data,
        ref_loss
    )

    loss_numpy = criterion.forward(
        logits_data, targets
    )

    assert loss_numpy.requires_grad is False

    check(
        "10b. NumPy input forward",
        loss_numpy.data,
        ref_loss
    )

    # =====================================================
    # 11. Single Vocabulary
    # =====================================================

    single_data = np.random.randn(B, T, 1)

    single_targets = np.zeros(
        (B, T), dtype=int
    )

    x_single = Tensor(
        single_data, requires_grad=True
    )

    loss_single = criterion.forward(
        x_single, single_targets
    )

    loss_single.backward()

    check(
        "11a. Single vocabulary forward",
        loss_single.data,
        0.0
    )

    check(
        "11b. Single vocabulary backward",
        x_single.grad,
        np.zeros_like(single_data)
    )

    # =====================================================
    # 12. Invalid Inputs
    # =====================================================

    invalid_cases = [

        (
            "Invalid logits dimension",
            np.zeros((B, M)),
            targets,
            ValueError
        ),

        (
            "Empty batch",
            np.zeros((0, T, M)),
            np.zeros((0, T), dtype=int),
            ValueError
        ),

        (
            "Empty sequence",
            np.zeros((B, 0, M)),
            np.zeros((B, 0), dtype=int),
            ValueError
        ),

        (
            "Empty vocabulary",
            np.zeros((B, T, 0)),
            targets,
            ValueError
        ),

        (
            "Invalid target shape",
            logits_data,
            np.zeros((B, T, 1), dtype=int),
            ValueError
        ),

        (
            "Floating-point targets",
            logits_data,
            targets.astype(float),
            TypeError
        ),

        (
            "Boolean targets",
            logits_data,
            targets.astype(bool),
            TypeError
        ),

        (
            "Negative targets",
            logits_data,
            np.full((B, T), -1),
            IndexError
        ),

        (
            "Out-of-bounds targets",
            logits_data,
            np.full((B, T), M),
            IndexError
        )
    ]

    for name, data, labels, expected_error in invalid_cases:

        try:
            criterion.forward(data, labels)

        except expected_error:
            print(f"[PASS] 12. {name}")

        else:
            raise AssertionError(
                f"{name}: expected "
                f"{expected_error.__name__}"
            )

    print("=" * 72)
    print("All Cross-Entropy Loss tests passed!")
    print("=" * 72)