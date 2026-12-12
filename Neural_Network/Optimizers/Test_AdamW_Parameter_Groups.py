import numpy as np
import torch

from Auto_Diff.Tensor import Tensor
from Neural_Network.Optimizers.AdamW import AdamW
from Neural_Network.Transformer.Transformer_Model import Transformer_Model
from Neural_Network.Loss.Cross_Entropy_Loss import Cross_Entropy_Loss


rng = np.random.default_rng(42)

ATOL = 1e-12
RTOL = 1e-10


def check(name, actual, expected):

    np.testing.assert_allclose(
        actual,
        expected,
        atol=ATOL,
        rtol=RTOL
    )

    error = np.max(np.abs(actual - expected))

    print(f"{name:<45} Error: {error:.3e}  PASS")


def expect_error(name, error_type, function):

    try:
        function()
    except error_type:
        print(f"{name:<45} PASS")
    else:
        raise AssertionError(f"{name}: expected exception")


# ==================================================
# Test 1: Parameter groups against PyTorch
# ==================================================

print("\n========== Test 1: PyTorch Comparison ==========\n")

shapes = [(4, 5), (3, 4), (5,), (1, 4)]
decays = [0.01, 0.1, 0.0, 0.0]

initial_data = [
    rng.standard_normal(shape)
    for shape in shapes
]

params = [
    Tensor(data.copy(), requires_grad=True)
    for data in initial_data
]

torch_params = [
    torch.tensor(
        data.copy(),
        dtype=torch.float64,
        requires_grad=True
    )
    for data in initial_data
]

groups = [
    {
        "params": [p],
        "weight_decay": wd
    }
    for p, wd in zip(params, decays)
]

torch_groups = [
    {
        "params": [p],
        "weight_decay": wd
    }
    for p, wd in zip(torch_params, decays)
]

optimizer = AdamW(groups, lr=0.003)

torch_optimizer = torch.optim.AdamW(
    torch_groups,
    lr=0.003,
    betas=(0.9, 0.999),
    eps=1e-8,
    foreach=False,
    fused=False
)

max_parameter_error = 0.0
max_momentum_error = 0.0
max_velocity_error = 0.0

for step in range(1, 101):

    for p, tp in zip(params, torch_params):

        gradient = rng.standard_normal(p.data.shape)

        p.grad[...] = gradient

        tp.grad = torch.tensor(
            gradient,
            dtype=torch.float64
        )

    optimizer.step()
    torch_optimizer.step()

    assert optimizer.t == step

    for i, (p, tp) in enumerate(
        zip(params, torch_params)
    ):

        state = torch_optimizer.state[tp]

        expected_p = tp.detach().numpy()
        expected_m = state["exp_avg"].numpy()
        expected_v = state["exp_avg_sq"].numpy()

        assert int(state["step"].item()) == step

        np.testing.assert_allclose(
            p.data, expected_p,
            atol=ATOL, rtol=RTOL
        )

        np.testing.assert_allclose(
            optimizer.momentum[i], expected_m,
            atol=ATOL, rtol=RTOL
        )

        np.testing.assert_allclose(
            optimizer.velocity[i], expected_v,
            atol=ATOL, rtol=RTOL
        )

        max_parameter_error = max(
            max_parameter_error,
            np.max(np.abs(p.data - expected_p))
        )

        max_momentum_error = max(
            max_momentum_error,
            np.max(np.abs(
                optimizer.momentum[i] - expected_m
            ))
        )

        max_velocity_error = max(
            max_velocity_error,
            np.max(np.abs(
                optimizer.velocity[i] - expected_v
            ))
        )

print(f"100-step parameter error: {max_parameter_error:.3e}")
print(f"100-step momentum error:  {max_momentum_error:.3e}")
print(f"100-step velocity error:  {max_velocity_error:.3e}")
print("PyTorch parameter groups comparison: PASS")


# ==================================================
# Test 2: Pure weight decay
# ==================================================

print("\n========== Test 2: Pure Weight Decay ==========\n")

W = Tensor(
    rng.standard_normal((4, 5)),
    requires_grad=True
)

gamma = Tensor(
    rng.standard_normal(5),
    requires_grad=True
)

beta = Tensor(
    rng.standard_normal(5),
    requires_grad=True
)

b = Tensor(
    rng.standard_normal((1, 5)),
    requires_grad=True
)

W_initial = W.data.copy()
gamma_initial = gamma.data.copy()
beta_initial = beta.data.copy()
b_initial = b.data.copy()

lr = 0.01
wd = 0.1
num_steps = 50

optimizer = AdamW(
    [
        {
            "params": [W],
            "weight_decay": wd
        },
        {
            "params": [gamma, beta, b],
            "weight_decay": 0.0
        }
    ],
    lr=lr
)

for _ in range(num_steps):

    optimizer.zero_grad()
    optimizer.step()

expected_W = (
    (1.0 - lr * wd) ** num_steps
) * W_initial

check("Weight matrix decay", W.data, expected_W)

np.testing.assert_array_equal(
    gamma.data, gamma_initial
)

np.testing.assert_array_equal(
    beta.data, beta_initial
)

np.testing.assert_array_equal(
    b.data, b_initial
)

print("LayerNorm gamma unchanged: PASS")
print("LayerNorm beta unchanged:  PASS")
print("FFN bias unchanged:        PASS")


# ==================================================
# Test 3: Default weight decay and compatibility
# ==================================================

print("\n========== Test 3: Default Settings ==========\n")

p1 = Tensor(np.ones((2, 3)), requires_grad=True)
p2 = Tensor(np.ones(3), requires_grad=True)

optimizer = AdamW(
    [
        {"params": [p1]},
        {
            "params": [p2],
            "weight_decay": 0.0
        }
    ],
    weight_decay=0.05
)

assert optimizer.weight_decays == [0.05, 0.0]

print("Default weight decay inheritance: PASS")

optimizer = AdamW(
    [p1, p2],
    weight_decay=0.03
)

assert optimizer.weight_decays == [0.03, 0.03]

print("Ordinary parameter list compatibility: PASS")


# ==================================================
# Test 4: Invalid parameter groups
# ==================================================

print("\n========== Test 4: Validation ==========\n")

expect_error(
    "Duplicate parameter across groups",
    ValueError,
    lambda: AdamW([
        {"params": [p1], "weight_decay": 0.01},
        {"params": [p1], "weight_decay": 0.0}
    ])
)

expect_error(
    "Duplicate parameter within group",
    ValueError,
    lambda: AdamW([
        {"params": [p1, p1]}
    ])
)

expect_error(
    "All groups empty",
    ValueError,
    lambda: AdamW([
        {"params": []},
        {"params": []}
    ])
)

expect_error(
    "Missing params field",
    ValueError,
    lambda: AdamW([
        {"weight_decay": 0.01}
    ])
)

for invalid_decay in [-0.01, np.nan, np.inf]:

    expect_error(
        f"Invalid group decay: {invalid_decay}",
        ValueError,
        lambda: AdamW([
            {
                "params": [p1],
                "weight_decay": invalid_decay
            }
        ])
    )

expect_error(
    "Mixed input: parameter then group",
    TypeError,
    lambda: AdamW([
        p1,
        {"params": [p2]}
    ])
)

expect_error(
    "Mixed input: group then parameter",
    TypeError,
    lambda: AdamW([
        {"params": [p1]},
        p2
    ])
)

frozen = Tensor(
    np.ones(3),
    requires_grad=False
)

expect_error(
    "Frozen parameter inside group",
    ValueError,
    lambda: AdamW([
        {"params": [frozen]}
    ])
)


# ==================================================
# Test 5: Transformer parameter classification
# ==================================================

print("\n========== Test 5: Transformer Groups ==========\n")

np.random.seed(42)

model = Transformer_Model(
    vocab_size=11,
    max_seq_len=16,
    num_layers=3,
    d_model=8,
    num_heads=3,
    d_k=4,
    d_v=6,
    d_ff=32
)

groups = model.parameter_groups(
    weight_decay=0.01
)

decay_params = groups[0]["params"]
no_decay_params = groups[1]["params"]

decay_ids = {id(p) for p in decay_params}
no_decay_ids = {id(p) for p in no_decay_params}
all_ids = {id(p) for p in model.parameters()}

assert decay_ids.isdisjoint(no_decay_ids)
assert decay_ids | no_decay_ids == all_ids

assert len(decay_ids) == len(decay_params)
assert len(no_decay_ids) == len(no_decay_params)

assert len(decay_params) == 6 * model.num_layers + 2
assert len(no_decay_params) == 6 * model.num_layers + 2

assert groups[0]["weight_decay"] == 0.01
assert groups[1]["weight_decay"] == 0.0

# Check embeddings
assert id(model.token_embedding.E) in decay_ids
assert id(model.position_embedding.R) in decay_ids

# Check every Transformer Block
for block in model.transformer_stack.blocks:

    for p in block.LN1.parameters():
        assert id(p) in no_decay_ids

    for p in block.LN2.parameters():
        assert id(p) in no_decay_ids

    for p in block.MHA.parameters():
        assert id(p) in decay_ids

    for layer in block.FFN.FFN.layers:

        assert id(layer.W) in decay_ids
        assert id(layer.b) in no_decay_ids

# Check final LayerNorm
for p in model.transformer_stack.LN_final.parameters():
    assert id(p) in no_decay_ids

# Check weight tying
assert (
    model.lm_head.embedding_weight
    is model.token_embedding.E
)

optimizer = AdamW(groups)

assert sum(
    p is model.token_embedding.E
    for p in optimizer.parameters
) == 1

# Check frozen parameter exclusion
frozen_param = model.token_embedding.E

frozen_param.requires_grad = False

try:

    frozen_groups = model.parameter_groups()

    assert all(
        p is not frozen_param
        for group in frozen_groups
        for p in group["params"]
    )

finally:

    frozen_param.requires_grad = True

print("Parameter groups disjoint: PASS")
print("Parameter groups complete: PASS")
print("Embedding classification:  PASS")
print("Attention classification:  PASS")
print("LayerNorm classification:  PASS")
print("FFN bias classification:   PASS")
print("Weight tying uniqueness:   PASS")
print("Frozen parameter exclusion: PASS")

print(f"Decay tensors:    {len(decay_params)}")
print(f"No-decay tensors: {len(no_decay_params)}")


# ==================================================
# Test 6: Transformer integration against PyTorch
# ==================================================

print("\n========== Test 6: Transformer Integration ==========\n")

optimizer = AdamW(
    model.parameter_groups(weight_decay=0.01),
    lr=0.003
)

criterion = Cross_Entropy_Loss()

# Create PyTorch parameters in the same flattened order
torch_params = [
    torch.tensor(
        p.data.copy(),
        dtype=torch.float64,
        requires_grad=True
    )
    for p in optimizer.parameters
]

torch_groups = [
    {
        "params": [tp],
        "weight_decay": wd
    }
    for tp, wd in zip(
        torch_params,
        optimizer.weight_decays
    )
]

torch_optimizer = torch.optim.AdamW(
    torch_groups,
    lr=0.003,
    betas=(0.9, 0.999),
    eps=1e-8,
    foreach=False,
    fused=False
)

# Fixed next-token prediction batch
tokens = rng.integers(
    0,
    model.vocab_size,
    size=(2, 6)
)

inputs = tokens[:, :-1]
targets = tokens[:, 1:]

loss_history = []
max_integration_error = 0.0

for step in range(1, 21):

    optimizer.zero_grad()

    logits = model.forward(inputs)

    loss = criterion.forward(
        logits,
        targets
    )

    assert np.isfinite(loss.data).all()

    loss_history.append(float(loss.data))

    loss.backward()

    # Supply identical gradients to PyTorch AdamW
    for p, tp in zip(
        optimizer.parameters,
        torch_params
    ):

        assert p.grad is not None
        assert np.all(np.isfinite(p.grad))

        tp.grad = torch.tensor(
            p.grad.copy(),
            dtype=torch.float64
        )

    optimizer.step()
    torch_optimizer.step()

    for p, tp in zip(
        optimizer.parameters,
        torch_params
    ):

        expected = tp.detach().numpy()

        np.testing.assert_allclose(
            p.data,
            expected,
            atol=ATOL,
            rtol=RTOL
        )

        max_integration_error = max(
            max_integration_error,
            np.max(np.abs(p.data - expected))
        )

    if step == 1 or step % 5 == 0:

        print(
            f"Step {step:02d} | "
            f"Loss: {float(loss.data):.8f}"
        )

final_loss = float(
    criterion.forward(
        model.forward(inputs),
        targets
    ).data
)

assert np.isfinite(final_loss)

assert final_loss < loss_history[0], (
    "Loss did not decrease on the fixed batch."
)

print(f"\nInitial loss: {loss_history[0]:.8f}")
print(f"Final loss:   {final_loss:.8f}")
print(f"Integration parameter error: {max_integration_error:.3e}")

print("Transformer forward:        PASS")
print("Cross-entropy loss:         PASS")
print("Transformer backward:       PASS")
print("Grouped optimizer step:     PASS")
print("PyTorch optimizer agreement: PASS")
print("Fixed-batch loss reduction: PASS")

print("\n==============================================")
print("ALL ADAMW PARAMETER GROUPS TESTS PASSED!")
print("==============================================\n")