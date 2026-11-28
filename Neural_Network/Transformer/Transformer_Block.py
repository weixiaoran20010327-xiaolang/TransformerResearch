# Pre-LN Transformer Block
# Layer normalization is applied before each sublayer
# (Multi-Head Attention and Feed-Forward Network).
# Residual connections preserve the identity path,
# improving gradient flow and training stability.
#
# H = X + MHA(LayerNorm(X))
# Y = H + FFN(LayerNorm(H))
#
# Input shape:  (B, T, d_model)
# Output shape: (B, T, d_model)

import numpy as np

from Auto_Diff.Tensor import Tensor

from Neural_Network.Normalization.Layer_Normalization import Layer_Normalization
from Neural_Network.Attention.Multi_Head_Attention import Multi_Head_Attention
from Neural_Network.Layers.Feed_Forward_Network import Feed_Forward_Network

class Transformer_Block:

    def __init__(self, d_model, num_heads, d_k, d_v, d_ff):
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_k
        self.d_v = d_v
        self.d_ff = d_ff

        self.LN1 = Layer_Normalization(d_model)

        self.MHA = Multi_Head_Attention(
            d_model=d_model,
            num_heads=num_heads,
            d_k=d_k,
            d_v=d_v,
            causal=True
        )

        self.LN2 = Layer_Normalization(d_model)

        self.FFN = Feed_Forward_Network(
            d_model=d_model,
            d_ff=d_ff
        )

    def forward(self, inputs):

        inputs = inputs if isinstance(inputs, Tensor) else Tensor(inputs, requires_grad=False)
        
        outputs1 = self.LN1.forward(inputs)
        outputs2 = self.MHA.forward(outputs1)

        # First residual connection
        Z = inputs + outputs2

        outputs3 = self.LN2.forward(Z)
        outputs4 = self.FFN.forward(outputs3)

        # Second residual connection
        outputs = Z + outputs4

        return outputs

    def parameters(self):

        return (
            self.LN1.parameters()
            + self.MHA.parameters()
            + self.LN2.parameters()
            + self.FFN.parameters()
        )
        




if __name__ == "__main__":

    import torch
    import torch.nn.functional as F

    np.random.seed(42)
    torch.manual_seed(42)

    B = 2
    T = 5
    d_model = 8
    num_heads = 3
    d_k = 4
    d_v = 6
    d_ff = 32

    atol = 1e-10
    rtol = 1e-8

    def check(name, actual, expected):

        assert actual.shape == expected.shape, \
            f"{name}: shape mismatch"

        assert np.all(np.isfinite(actual)), \
            f"{name}: non-finite values detected"

        max_error = np.max(np.abs(actual - expected))

        relative_error = (
            np.linalg.norm(actual - expected)
            / max(np.linalg.norm(expected), 1e-15)
        )

        np.testing.assert_allclose(
            actual, expected,
            atol=atol, rtol=rtol
        )

        print(
            f"{name:<25}"
            f"Max error: {max_error:.3e}    "
            f"Relative error: {relative_error:.3e}    PASS"
        )

    # ==================================================
    # Test 1: Forward and backward against PyTorch
    # ==================================================

    print("\n========== Forward and Backward ==========\n")

    X_data = np.random.randn(B, T, d_model)

    # Random upstream gradient
    G = np.random.randn(B, T, d_model)

    X = Tensor(X_data.copy(), requires_grad=True)

    block = Transformer_Block(
        d_model=d_model,
        num_heads=num_heads,
        d_k=d_k,
        d_v=d_v,
        d_ff=d_ff
    )

    params = block.parameters()

    param_names = [
        "LN1 gamma",
        "LN1 beta",
        "MHA W_Q",
        "MHA W_K",
        "MHA W_V",
        "MHA W_O",
        "LN2 gamma",
        "LN2 beta",
        "FFN W1",
        "FFN b1",
        "FFN W2",
        "FFN b2"
    ]

    assert len(params) == len(param_names)

    # Use nontrivial normalization parameters and biases
    for i in [0, 6]:
        params[i].data[...] = (
            1.0 + 0.2 * np.random.randn(*params[i].data.shape)
        )

    for i in [1, 7, 9, 11]:
        params[i].data[...] = (
            0.2 * np.random.randn(*params[i].data.shape)
        )

    # Our implementation
    Y = block.forward(X)

    assert Y.data.shape == (B, T, d_model)

    loss = (Y * Tensor(G, requires_grad=False)).sum()

    loss.backward()

    # ==================================================
    # PyTorch reference implementation
    # ==================================================

    X_torch = torch.tensor(
        X_data,
        dtype=torch.float64,
        requires_grad=True
    )

    torch_params = [
        torch.tensor(
            p.data.copy(),
            dtype=torch.float64,
            requires_grad=True
        )
        for p in params
    ]

    (
        gamma1, beta1,
        W_Q, W_K, W_V, W_O,
        gamma2, beta2,
        W1, b1, W2, b2
    ) = torch_params

    # First Layer Normalization
    U = F.layer_norm(
        X_torch,
        normalized_shape=(d_model,),
        weight=gamma1,
        bias=beta1,
        eps=block.LN1.eps
    )

    # Multi-Head Attention
    Q = U @ W_Q
    K = U @ W_K
    V = U @ W_V

    Q = Q.reshape(
        B, T, num_heads, d_k
    ).permute(0, 2, 1, 3)

    K = K.reshape(
        B, T, num_heads, d_k
    ).permute(0, 2, 3, 1)

    V = V.reshape(
        B, T, num_heads, d_v
    ).permute(0, 2, 1, 3)

    S = (Q @ K) / np.sqrt(d_k)

    # Causal mask
    mask = torch.triu(
        torch.ones(T, T, dtype=torch.bool),
        diagonal=1
    )

    S = S.masked_fill(mask, float("-inf"))

    A = torch.softmax(S, dim=-1)

    attention_output = A @ V

    attention_output = attention_output.permute(
        0, 2, 1, 3
    ).reshape(B, T, num_heads * d_v)

    attention_output = attention_output @ W_O

    # First residual connection
    Z_torch = X_torch + attention_output

    # Second Layer Normalization
    U2 = F.layer_norm(
        Z_torch,
        normalized_shape=(d_model,),
        weight=gamma2,
        bias=beta2,
        eps=block.LN2.eps
    )

    # Feed-Forward Network
    hidden = torch.relu(U2 @ W1 + b1)

    ffn_output = hidden @ W2 + b2

    # Second residual connection
    Y_torch = Z_torch + ffn_output

    G_torch = torch.tensor(G, dtype=torch.float64)

    loss_torch = (Y_torch * G_torch).sum()

    loss_torch.backward()

    # ==================================================
    # Compare forward and backward results
    # ==================================================

    check(
        "Forward output",
        Y.data,
        Y_torch.detach().numpy()
    )

    check(
        "Loss",
        loss.data,
        loss_torch.detach().numpy()
    )

    check(
        "Input gradient",
        X.grad,
        X_torch.grad.numpy()
    )

    for name, p, p_torch in zip(
        param_names, params, torch_params
    ):

        assert p.grad is not None
        assert p_torch.grad is not None

        check(
            name + " gradient",
            p.grad,
            p_torch.grad.numpy()
        )

    # ==================================================
    # Test 2: Causal independence
    # ==================================================

    print("\n========== Causal Independence ==========\n")

    Y_original = block.forward(X_data).data

    split = 3

    X_modified = X_data.copy()

    # Modify future tokens only
    X_modified[:, split:, :] += (
        10.0 * np.random.randn(B, T - split, d_model)
    )

    Y_modified = block.forward(X_modified).data

    check(
        "Past token outputs",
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

    print(f"Future output change: {future_change:.3e}")

    # ==================================================
    # Test 3: Batch independence
    # ==================================================

    print("\n========== Batch Independence ==========\n")

    X_modified = X_data.copy()

    X_modified[1, :, :] += (
        10.0 * np.random.randn(T, d_model)
    )

    Y_modified = block.forward(X_modified).data

    check(
        "Unchanged batch",
        Y_modified[0],
        Y_original[0]
    )

    # ==================================================
    # Test 4: Identity mapping
    # ==================================================

    print("\n========== Identity Mapping ==========\n")

    identity_block = Transformer_Block(
        d_model=d_model,
        num_heads=num_heads,
        d_k=d_k,
        d_v=d_v,
        d_ff=d_ff
    )

    # Set the Attention output projection to zero
    identity_block.MHA.W_O.data.fill(0.0)

    # Set the FFN output layer to zero
    _, _, W2_identity, b2_identity = (
        identity_block.FFN.parameters()
    )

    W2_identity.data.fill(0.0)
    b2_identity.data.fill(0.0)

    X_identity = Tensor(
        X_data.copy(),
        requires_grad=True
    )

    Y_identity = identity_block.forward(X_identity)

    check(
        "Identity forward",
        Y_identity.data,
        X_data
    )

    loss_identity = (
        Y_identity * Tensor(G, requires_grad=False)
    ).sum()

    loss_identity.backward()

    check(
        "Identity input gradient",
        X_identity.grad,
        G
    )

    # ==================================================
    # Test 5: Parameter count
    # ==================================================

    print("\n========== Parameter Count ==========\n")

    expected_ln = 4 * d_model

    expected_mha = (
        2 * d_model * num_heads * d_k
        + 2 * d_model * num_heads * d_v
    )

    expected_ffn = (
        2 * d_model * d_ff
        + d_ff
        + d_model
    )

    expected_count = (
        expected_ln
        + expected_mha
        + expected_ffn
    )

    actual_count = sum(
        p.data.size for p in params
    )

    assert len(params) == 12
    assert len({id(p) for p in params}) == 12
    assert all(p.requires_grad for p in params)
    assert actual_count == expected_count

    print(f"Parameter tensors:        {len(params)}")
    print(f"Actual parameter count:   {actual_count}")
    print(f"Expected parameter count: {expected_count}")
    print("Parameter count: PASS")

    print("\n==========================================")
    print("All Transformer Block tests passed!")
    print("==========================================\n")

        
        