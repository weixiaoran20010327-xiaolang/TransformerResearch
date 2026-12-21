import numpy as np

from Auto_Diff.Tensor import Tensor

from Neural_Network.Embedding.Token_Embedding import Token_Embedding
from Neural_Network.Embedding.Positional_Embedding import Positional_Embedding
from Neural_Network.Transformer.Transformer_Stack import Transformer_Stack
from Neural_Network.Transformer.Language_Model_Head import Language_Model_Head

class Transformer_Model:

    def __init__(
        self,
        vocab_size,
        max_seq_len,
        num_layers,
        d_model,
        num_heads,
        d_k,
        d_v,
        d_ff
    ):
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.num_layers = num_layers
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_k
        self.d_v = d_v
        self.d_ff = d_ff

        self.token_embedding = Token_Embedding(
            vocab_size, d_model, std=0.02
        )

        self.position_embedding = Positional_Embedding(
            max_seq_len, d_model, std=0.02
        )

        self.transformer_stack = Transformer_Stack(
            num_layers, d_model, num_heads, d_k, d_v, d_ff
        )
        
        self.lm_head = Language_Model_Head(
            self.token_embedding.E
        )

    def forward(self, inputs_indices):

        inputs_indices = np.asarray(inputs_indices)

        if inputs_indices.ndim != 2:
            raise ValueError(
                "Input indices must have shape (B, T)."
            )

        B, T = inputs_indices.shape

        if B <= 0 or T <= 0:
            raise ValueError(
                "Batch size and sequence length must be positive."
            )

        if T > self.max_seq_len:
            raise ValueError(
                "Sequence length exceeds max_seq_len."
            )

        X_token = self.token_embedding.forward(inputs_indices)
        seq_len = X_token.data.shape[1]
        X_position = self.position_embedding.forward(seq_len)

        X = X_token + X_position
        S = self.transformer_stack.forward(X)
        return self.lm_head.forward(S)

    def parameters(self):
        params = []
        seen = set()

        for module in (
            self.token_embedding,
            self.position_embedding,
            self.transformer_stack,
            self.lm_head,
        ):
            for param in module.parameters():

                param_id = id(param)
                if param.requires_grad and param_id not in seen:
                    params.append(param)
                    seen.add(param_id)

        return params

    def named_parameters(self) -> dict[str, Tensor]:
        # Include frozen weights. The LM head shares the token embedding.
        params = {
            "token_embedding.E": self.token_embedding.E,
            "position_embedding.R": self.position_embedding.R,
        }
        for i, block in enumerate(self.transformer_stack.blocks):
            prefix = f"transformer_stack.blocks.{i}."
            params[prefix + "LN1.gamma"] = block.LN1.gamma
            params[prefix + "LN1.beta"] = block.LN1.beta
            params[prefix + "MHA.W_Q"] = block.MHA.W_Q
            params[prefix + "MHA.W_K"] = block.MHA.W_K
            params[prefix + "MHA.W_V"] = block.MHA.W_V
            params[prefix + "MHA.W_O"] = block.MHA.W_O
            params[prefix + "LN2.gamma"] = block.LN2.gamma
            params[prefix + "LN2.beta"] = block.LN2.beta
            for j, layer in enumerate(block.FFN.FFN.layers, start=1):
                params[prefix + f"FFN.W{j}"] = layer.W
                params[prefix + f"FFN.b{j}"] = layer.b

        final = self.transformer_stack.LN_final
        params["transformer_stack.LN_final.gamma"] = final.gamma
        params["transformer_stack.LN_final.beta"] = final.beta
        return params

    def state_dict(self):
        return {
            name: param.data.copy()
            for name, param in self.named_parameters().items()
        }

    def load_state_dict(self, state):
        if not isinstance(state, dict):
            raise TypeError("Model state must be a dictionary.")

        params = self.named_parameters()
        if params.keys() != state.keys():
            raise ValueError(
                f"Missing keys: {params.keys() - state.keys()}, "
                f"unexpected keys: {state.keys() - params.keys()}."
            )

        # Validate the entire snapshot before changing any weights.
        for name, param in params.items():
            value = state[name]
            if not isinstance(value, np.ndarray) or value.dtype != param.data.dtype:
                raise TypeError(f"{name} must be a NumPy array of dtype {param.data.dtype}.")
            if value.shape != param.data.shape:
                raise ValueError(f"{name}: expected shape {param.data.shape}, got {value.shape}.")

        for name, param in params.items():
            param.data[...] = state[name]

    def parameter_groups(self, weight_decay=0.01):

        if not np.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError(
                "weight_decay must be finite and non-negative."
            )

        no_decay_ids = set()

        # 1. Transformer Blocks
        for block in self.transformer_stack.blocks:

            # Layer Normalization
            for param in block.LN1.parameters():
                no_decay_ids.add(id(param))

            for param in block.LN2.parameters():
                no_decay_ids.add(id(param))

            # FFN biases
            for layer in block.FFN.FFN.layers:
                no_decay_ids.add(id(layer.b))

        # 2. Final Layer Normalization
        for param in self.transformer_stack.LN_final.parameters():
            no_decay_ids.add(id(param))

        # 3. Partition all trainable parameters
        decay_params = []
        no_decay_params = []

        for param in self.parameters():

            if id(param) in no_decay_ids:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        # 4. Construct parameter groups
        return [
            {
                "params": decay_params,
                "weight_decay": weight_decay
            },
            {
                "params": no_decay_params,
                "weight_decay": 0.0
            }
        ]




if __name__ == "__main__":

    import numpy as np
    import torch
    import torch.nn.functional as F

    from Neural_Network.Loss.Cross_Entropy_Loss import (
        Cross_Entropy_Loss
    )

    np.random.seed(42)
    torch.manual_seed(42)

    ATOL = 1e-10
    RTOL = 1e-8

    # =====================================================
    # Model Configuration
    # =====================================================

    B = 2
    T = 5

    M = 11
    T_max = 16

    L = 3
    d = 8
    H = 3
    d_k = 4
    d_v = 6
    d_ff = 32

    model = Transformer_Model(
        vocab_size=M,
        max_seq_len=T_max,
        num_layers=L,
        d_model=d,
        num_heads=H,
        d_k=d_k,
        d_v=d_v,
        d_ff=d_ff
    )

    criterion = Cross_Entropy_Loss()

    # Repeated token IDs intentionally included
    input_ids = np.array([
        [1, 3, 1, 5, 2],
        [4, 1, 4, 6, 3]
    ], dtype=np.int64)

    targets = np.array([
        [3, 1, 5, 2, 7],
        [1, 4, 6, 3, 8]
    ], dtype=np.int64)

    # =====================================================
    # Helper Functions
    # =====================================================

    def check(name, actual, expected):

        actual = np.asarray(actual)
        expected = np.asarray(expected)

        assert actual.shape == expected.shape, (
            f"{name}: shape mismatch "
            f"{actual.shape} != {expected.shape}"
        )

        np.testing.assert_allclose(
            actual,
            expected,
            atol=ATOL,
            rtol=RTOL
        )

        error = np.max(np.abs(actual - expected))

        print(
            f"[PASS] {name:<48} "
            f"error = {error:.3e}"
        )

        return error

    def to_torch(param):

        return torch.tensor(
            param.data,
            dtype=torch.float64,
            requires_grad=True
        )

    def torch_layer_norm(x, gamma, beta, eps=1e-5):

        mean = x.mean(dim=-1, keepdim=True)

        centered = x - mean

        var = (centered ** 2).mean(
            dim=-1, keepdim=True
        )

        return (
            gamma * centered / torch.sqrt(var + eps)
            + beta
        )

    # =====================================================
    # Construct Named Parameters
    # =====================================================

    named_params = [
        ("Token Embedding.E", model.token_embedding.E),
        ("Position Embedding.R", model.position_embedding.R)
    ]

    block_param_names = [
        "LN1.gamma",
        "LN1.beta",
        "Attention.W_Q",
        "Attention.W_K",
        "Attention.W_V",
        "Attention.W_O",
        "LN2.gamma",
        "LN2.beta",
        "FFN.W1",
        "FFN.b1",
        "FFN.W2",
        "FFN.b2"
    ]

    for i, block in enumerate(
        model.transformer_stack.blocks
    ):

        block_params = block.parameters()

        assert len(block_params) == 12

        for name, param in zip(
            block_param_names, block_params
        ):

            named_params.append(
                (f"Block {i + 1}.{name}", param)
            )

    final_ln_params = (
        model.transformer_stack.LN_final.parameters()
    )

    named_params.extend([
        ("Final LN.gamma", final_ln_params[0]),
        ("Final LN.beta", final_ln_params[1])
    ])

    # Independent PyTorch parameter tensors
    torch_params = {
        name: to_torch(param)
        for name, param in named_params
    }

    # =====================================================
    # Independent PyTorch Reference Model
    # =====================================================

    def torch_forward(
        indices,
        params,
        E_input=None,
        E_output=None
    ):

        indices = torch.as_tensor(
            indices, dtype=torch.long
        )

        batch_size, seq_len = indices.shape

        if E_input is None:
            E_input = params["Token Embedding.E"]

        if E_output is None:
            E_output = params["Token Embedding.E"]

        R = params["Position Embedding.R"]

        # Token and Position Embeddings
        X_token = E_input[indices]

        X_position = R[:seq_len].unsqueeze(0)

        X = X_token + X_position

        # Transformer Blocks
        for i in range(L):

            prefix = f"Block {i + 1}."

            # ---------------------------------------------
            # Pre-LayerNorm
            # ---------------------------------------------

            U = torch_layer_norm(
                X,
                params[prefix + "LN1.gamma"],
                params[prefix + "LN1.beta"]
            )

            # ---------------------------------------------
            # Multi-Head Causal Self-Attention
            # ---------------------------------------------

            W_Q = params[prefix + "Attention.W_Q"]
            W_K = params[prefix + "Attention.W_K"]
            W_V = params[prefix + "Attention.W_V"]
            W_O = params[prefix + "Attention.W_O"]

            Q = (U @ W_Q).reshape(
                batch_size, seq_len, H, d_k
            ).permute(0, 2, 1, 3)

            K = (U @ W_K).reshape(
                batch_size, seq_len, H, d_k
            ).permute(0, 2, 3, 1)

            V = (U @ W_V).reshape(
                batch_size, seq_len, H, d_v
            ).permute(0, 2, 1, 3)

            scores = (Q @ K) / np.sqrt(d_k)

            causal_mask = torch.triu(
                torch.ones(
                    seq_len,
                    seq_len,
                    dtype=torch.bool
                ),
                diagonal=1
            )

            scores = scores.masked_fill(
                causal_mask, float("-inf")
            )

            A = torch.softmax(scores, dim=-1)

            Z = (A @ V).permute(
                0, 2, 1, 3
            ).reshape(
                batch_size, seq_len, H * d_v
            )

            attention_output = Z @ W_O

            X = X + attention_output

            # ---------------------------------------------
            # Pre-LayerNorm + FFN
            # ---------------------------------------------

            U = torch_layer_norm(
                X,
                params[prefix + "LN2.gamma"],
                params[prefix + "LN2.beta"]
            )

            W1 = params[prefix + "FFN.W1"]
            b1 = params[prefix + "FFN.b1"]

            W2 = params[prefix + "FFN.W2"]
            b2 = params[prefix + "FFN.b2"]

            FFN_output = (
                torch.relu(U @ W1 + b1) @ W2 + b2
            )

            X = X + FFN_output

        # Final Layer Normalization
        X = torch_layer_norm(
            X,
            params["Final LN.gamma"],
            params["Final LN.beta"]
        )

        # Language Model Head with Weight Tying
        return X @ E_output.T

    print("=" * 80)
    print("Complete Transformer Model: End-to-End Tests")
    print("=" * 80)

    # =====================================================
    # 01-02. Forward Logits and Cross-Entropy
    # =====================================================

    logits = model.forward(input_ids)

    loss = criterion.forward(logits, targets)

    loss.backward()

    torch_logits = torch_forward(
        input_ids, torch_params
    )

    torch_targets = torch.tensor(
        targets, dtype=torch.long
    )

    torch_loss = F.cross_entropy(
        torch_logits.reshape(-1, M),
        torch_targets.reshape(-1),
        reduction="mean"
    )

    torch_loss.backward()

    assert logits.data.shape == (B, T, M)

    check(
        "01. End-to-end forward logits",
        logits.data,
        torch_logits.detach().numpy()
    )

    check(
        "02. End-to-end cross-entropy",
        loss.data,
        torch_loss.item()
    )

    # =====================================================
    # 03. All Parameter Gradients
    # =====================================================

    print("-" * 80)
    print("Parameter Gradient Verification")
    print("-" * 80)

    max_grad_error = 0.0
    max_grad_name = None

    for name, param in named_params:

        ref_param = torch_params[name]

        assert param.grad is not None, (
            f"{name}: missing gradient"
        )

        assert ref_param.grad is not None

        assert np.isfinite(param.grad).all(), (
            f"{name}: non-finite gradient"
        )

        error = check(
            name,
            param.grad,
            ref_param.grad.detach().numpy()
        )

        if error > max_grad_error:

            max_grad_error = error
            max_grad_name = name

    print("-" * 80)

    print(
        f"[PASS] 03. All {len(named_params)} "
        "parameter gradients"
    )

    print(
        f"Maximum gradient error: "
        f"{max_grad_error:.3e}"
    )

    print(f"Parameter: {max_grad_name}")

    # Save the original shared gradient
    shared_grad = model.token_embedding.E.grad.copy()

    # =====================================================
    # 04. Weight Tying Object Identity
    # =====================================================

    assert (
        model.token_embedding.E
        is model.lm_head.embedding_weight
    )

    print("[PASS] 04. Weight tying object identity")

    # =====================================================
    # 05. Weight Tying Gradient Decomposition
    # =====================================================

    E_data = model.token_embedding.E.data

    E_input = torch.tensor(
        E_data,
        dtype=torch.float64,
        requires_grad=True
    )

    E_output = torch.tensor(
        E_data,
        dtype=torch.float64,
        requires_grad=True
    )

    # Separate input and output embedding parameters
    split_logits = torch_forward(
        input_ids,
        torch_params,
        E_input=E_input,
        E_output=E_output
    )

    split_loss = F.cross_entropy(
        split_logits.reshape(-1, M),
        torch_targets.reshape(-1),
        reduction="mean"
    )

    grad_input, grad_output = torch.autograd.grad(
        split_loss,
        (E_input, E_output)
    )

    grad_input = grad_input.detach().numpy()
    grad_output = grad_output.detach().numpy()

    check(
        "05a. Split embedding forward",
        split_logits.detach().numpy(),
        logits.data
    )

    check(
        "05b. Shared gradient decomposition",
        shared_grad,
        grad_input + grad_output
    )

    # Tokens absent from the input sequence
    unused_tokens = np.setdiff1d(
        np.arange(M),
        np.unique(input_ids)
    )

    check(
        "05c. Unused tokens: input gradient",
        grad_input[unused_tokens],
        np.zeros_like(grad_input[unused_tokens])
    )

    assert np.linalg.norm(
        grad_output[unused_tokens]
    ) > 1e-12

    print(
        "[PASS] 05d. Unused tokens receive "
        "output-path gradients"
    )

    print(
        f"Input-path gradient norm:  "
        f"{np.linalg.norm(grad_input):.6e}"
    )

    print(
        f"Output-path gradient norm: "
        f"{np.linalg.norm(grad_output):.6e}"
    )

    print(
        f"Shared gradient norm:      "
        f"{np.linalg.norm(shared_grad):.6e}"
    )

    # =====================================================
    # 06. Causal Independence
    # =====================================================

    original_logits = model.forward(
        input_ids
    ).data.copy()

    for cut in range(1, T):

        modified_ids = input_ids.copy()

        modified_ids[:, cut:] = (
            modified_ids[:, cut:] + 1
        ) % M

        modified_logits = model.forward(
            modified_ids
        ).data

        check(
            f"06a. Causality: prefix length {cut}",
            modified_logits[:, :cut, :],
            original_logits[:, :cut, :]
        )

    # Non-triviality check:
    # changing the future must affect at least
    # some of the future outputs.

    modified_ids = input_ids.copy()

    modified_ids[:, 2:] = (
        modified_ids[:, 2:] + 1
    ) % M

    modified_logits = model.forward(
        modified_ids
    ).data

    future_difference = np.max(
        np.abs(
            modified_logits[:, 2:, :]
            - original_logits[:, 2:, :]
        )
    )

    assert future_difference > 1e-10

    print(
        f"[PASS] 06b. Future outputs change: "
        f"{future_difference:.3e}"
    )

    # =====================================================
    # 07. Batch Independence
    # =====================================================

    modified_batch = input_ids.copy()

    modified_batch[1] = (
        modified_batch[1] + 1
    ) % M

    batch_logits = model.forward(
        modified_batch
    ).data

    check(
        "07a. Batch independence",
        batch_logits[0],
        original_logits[0]
    )

    single_logits = model.forward(
        input_ids[:1]
    ).data

    check(
        "07b. Single sample vs batched sample",
        single_logits[0],
        original_logits[0]
    )

    # =====================================================
    # 08. Parameter Count
    # =====================================================

    block_count = (
        2 * d * H * (d_k + d_v)
        + 2 * d * d_ff
        + d_ff
        + 5 * d
    )

    expected_count = (
        M * d
        + T_max * d
        + L * block_count
        + 2 * d
    )

    expected_tensor_count = 12 * L + 4

    params = model.parameters()

    actual_count = sum(
        param.data.size for param in params
    )

    assert actual_count == expected_count, (
        f"Parameter count mismatch: "
        f"{actual_count} != {expected_count}"
    )

    assert len(params) == expected_tensor_count

    print(
        f"[PASS] 08a. Parameter count: "
        f"{actual_count}"
    )

    print(
        f"[PASS] 08b. Parameter tensors: "
        f"{len(params)}"
    )

    # =====================================================
    # 09. Parameter Identity and Registration
    # =====================================================

    param_ids = [id(param) for param in params]

    assert len(param_ids) == len(set(param_ids))

    assert param_ids.count(
        id(model.token_embedding.E)
    ) == 1

    assert set(param_ids) == {
        id(param) for _, param in named_params
    }

    assert param_ids == [
        id(param) for param in model.parameters()
    ]

    print(
        "[PASS] 09. Unique and deterministic "
        "parameter registration"
    )

    # =====================================================
    # 10. Frozen Parameters
    # =====================================================

    E = model.token_embedding.E

    original_requires_grad = E.requires_grad

    try:

        E.requires_grad = False

        frozen_params = model.parameters()

        assert all(
            param is not E
            for param in frozen_params
        )

        assert len(frozen_params) == (
            expected_tensor_count - 1
        )

        assert sum(
            param.data.size
            for param in frozen_params
        ) == expected_count - M * d

        print(
            "[PASS] 10. Frozen shared parameter "
            "excluded from registration"
        )

    finally:

        E.requires_grad = original_requires_grad

    # =====================================================
    # 11. Shared Weight Update
    # =====================================================

    original_E = E.data.copy()

    try:

        # Simulate one parameter update
        E.data -= 0.01 * shared_grad

        updated_logits = model.forward(
            input_ids
        ).data

        assert (
            model.token_embedding.E
            is model.lm_head.embedding_weight
        )

        # Construct reference with updated shared weight
        updated_torch_params = dict(torch_params)

        updated_torch_params["Token Embedding.E"] = (
            torch.tensor(
                E.data,
                dtype=torch.float64
            )
        )

        with torch.no_grad():

            updated_ref_logits = torch_forward(
                input_ids,
                updated_torch_params
            )

        check(
            "11a. Updated shared weight forward",
            updated_logits,
            updated_ref_logits.numpy()
        )

        update_difference = np.max(
            np.abs(
                updated_logits - original_logits
            )
        )

        assert update_difference > 1e-12

        print(
            f"[PASS] 11b. Weight update changes logits: "
            f"{update_difference:.3e}"
        )

    finally:

        # Restore original parameter values
        E.data[...] = original_E

    # =====================================================
    # 12. Invalid Inputs
    # =====================================================

    invalid_cases = [

        (
            "One-dimensional input",
            np.zeros(T, dtype=int),
            ValueError
        ),

        (
            "Three-dimensional input",
            np.zeros((B, T, 1), dtype=int),
            ValueError
        ),

        (
            "Empty batch",
            np.zeros((0, T), dtype=int),
            ValueError
        ),

        (
            "Empty sequence",
            np.zeros((B, 0), dtype=int),
            ValueError
        ),

        (
            "Sequence exceeds maximum length",
            np.zeros((B, T_max + 1), dtype=int),
            ValueError
        ),

        (
            "Floating-point token IDs",
            input_ids.astype(float),
            TypeError
        ),

        (
            "Boolean token IDs",
            input_ids.astype(bool),
            TypeError
        ),

        (
            "Negative token IDs",
            np.full((B, T), -1, dtype=int),
            IndexError
        ),

        (
            "Out-of-bounds token IDs",
            np.full((B, T), M, dtype=int),
            IndexError
        )
    ]

    for name, indices, expected_error in invalid_cases:

        try:

            model.forward(indices)

        except expected_error:

            print(f"[PASS] 12. {name}")

        else:

            raise AssertionError(
                f"{name}: expected "
                f"{expected_error.__name__}"
            )

    groups = model.parameter_groups()

    decay_params = groups[0]["params"]
    no_decay_params = groups[1]["params"]

    decay_ids = {id(p) for p in decay_params}
    no_decay_ids = {id(p) for p in no_decay_params}
    all_ids = {id(p) for p in model.parameters()}

    assert decay_ids.isdisjoint(no_decay_ids)
    assert decay_ids | no_decay_ids == all_ids

    assert len(decay_params) == 6 * model.num_layers + 2
    assert len(no_decay_params) == 6 * model.num_layers + 2

    print("Decay tensors:", len(decay_params))
    print("No-decay tensors:", len(no_decay_params))
    print("Parameter groups: PASS")
    # =====================================================
    # Final Summary
    # =====================================================

    print("=" * 80)
    print("All Transformer Model tests passed!")
    print("-" * 80)

    print(f"Transformer blocks:       {L}")
    print(f"Vocabulary size:          {M}")
    print(f"Model dimension:          {d}")
    print(f"Maximum sequence length:  {T_max}")
    print(f"Trainable parameters:     {actual_count}")
    print(f"Unique parameter tensors: {len(params)}")
    print(f"Cross-entropy loss:       {float(loss.data):.10f}")
    print(f"Maximum gradient error:   {max_grad_error:.3e}")

    print("=" * 80)
