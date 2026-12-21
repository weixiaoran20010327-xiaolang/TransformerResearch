from numbers import Integral, Real

import numpy as np


class AdamW:

    def __init__(self, parameters, lr=0.001, weight_decay=0.01, beta1=0.9, beta2=0.999, epsilon=1e-8):
        if not np.isfinite(lr) or lr <= 0:
            raise ValueError("Learning rate must be finite and positive.")

        if not 0 <= beta1 < 1:
            raise ValueError("beta1 must be in [0, 1).")

        if not 0 <= beta2 < 1:
            raise ValueError("beta2 must be in [0, 1).")

        if not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be finite and positive.")

        if not np.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError("weight_decay must be finite and non-negative.")

        parameters = list(parameters)

        self.parameters = []
        self.weight_decays = []
        self._groups = []

        if not parameters:
            raise ValueError("Parameter list must not be empty.")

        # Case 1: Parameter groups
        if isinstance(parameters[0], dict):

            for group in parameters:

                if not isinstance(group, dict):
                    raise TypeError("Invalid parameter group.")

                if "params" not in group:
                    raise ValueError("Parameter group must contain params.")

                group_decay = group.get("weight_decay", weight_decay)

                if not np.isfinite(group_decay) or group_decay < 0:
                    raise ValueError(
                        "Group weight_decay must be finite and non-negative."
                    )

                start = len(self.parameters)
                for p in group["params"]:
                    self.parameters.append(p)
                    self.weight_decays.append(group_decay)
                self._groups.append((start, len(self.parameters), group_decay))

        # Case 2: Ordinary parameter list
        else:
            for p in parameters:

                if isinstance(p, dict):
                    raise TypeError("Mixed parameter formats are not supported.")

                self.parameters.append(p)
                self.weight_decays.append(weight_decay)

            self._groups.append((0, len(self.parameters), weight_decay))

        # Validate flattened parameters
        if not self.parameters:
            raise ValueError("Parameter list must not be empty.")

        seen = set()

        for p in self.parameters:

            if id(p) in seen:
                raise ValueError("Duplicate parameter detected.")

            if not p.requires_grad:
                raise ValueError("All parameters must require gradients.")

            seen.add(id(p))
    
        self.lr = lr
        self.weight_decay = weight_decay
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon

        self.momentum = [np.zeros_like(p.data) for p in self.parameters]
        self.velocity = [np.zeros_like(p.data) for p in self.parameters]
        self.t = 0

    def _parameter_names(self, named_parameters):
        if not isinstance(named_parameters, dict):
            raise TypeError("named_parameters must be a dictionary.")

        by_id = {}
        for name, param in named_parameters.items():
            if not isinstance(name, str) or not name:
                raise ValueError("Parameter names must be non-empty strings.")
            if id(param) in by_id:
                raise ValueError(f"Duplicate parameter registration: {name}.")
            by_id[id(param)] = name

        if any(id(p) not in by_id for p in self.parameters):
            raise ValueError("An optimizer parameter is missing from named_parameters.")
        return [by_id[id(p)] for p in self.parameters]

    def state_dict(self, named_parameters):
        names = self._parameter_names(named_parameters)
        groups = []
        for start, end, default in self._groups:
            # Empty groups have no entry in the flattened decay list.
            decay = self.weight_decays[start] if start < end else default
            if any(w != decay for w in self.weight_decays[start:end]):
                raise ValueError("Inconsistent weight decay within a parameter group.")
            groups.append({"params": names[start:end], "weight_decay": decay})

        return {
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "epsilon": self.epsilon,
            "t": self.t,
            "param_groups": groups,
            "momentum": {name: self.momentum[i].copy() for i, name in enumerate(names)},
            "velocity": {name: self.velocity[i].copy() for i, name in enumerate(names)},
        }

    @staticmethod
    def _validate_scalar(name, value):
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError(f"{name} must be a finite real number.")
        if name in ("lr", "epsilon") and value <= 0:
            raise ValueError(f"{name} must be positive.")
        if name in ("beta1", "beta2") and not 0 <= value < 1:
            raise ValueError(f"{name} must be in [0, 1).")
        if name == "weight_decay" and value < 0:
            raise ValueError("weight_decay must be non-negative.")

    def load_state_dict(self, state, named_parameters):
        names = self._parameter_names(named_parameters)
        scalars = ("lr", "weight_decay", "beta1", "beta2", "epsilon")
        keys = {*scalars, "t", "param_groups", "momentum", "velocity"}
        if not isinstance(state, dict) or state.keys() != keys:
            raise ValueError("Invalid AdamW state keys.")

        for key in scalars:
            self._validate_scalar(key, state[key])
        step = state["t"]
        if isinstance(step, bool) or not isinstance(step, Integral) or step < 0:
            raise ValueError("Step must be a non-negative integer.")

        saved_groups = state["param_groups"]
        if not isinstance(saved_groups, list) or len(saved_groups) != len(self._groups):
            raise ValueError("Parameter group count mismatch.")

        groups = []
        weight_decays = []
        for i, (start, end, _) in enumerate(self._groups):
            group = saved_groups[i]
            if not isinstance(group, dict) or group.keys() != {"params", "weight_decay"}:
                raise ValueError(f"Invalid parameter group {i}.")
            members = group["params"]
            if (not isinstance(members, list) or len(members) != end - start
                    or set(members) != set(names[start:end])):
                raise ValueError(f"Parameter membership mismatch in group {i}.")
            decay = group["weight_decay"]
            self._validate_scalar("weight_decay", decay)
            groups.append((start, end, decay))
            weight_decays.extend([decay] * (end - start))

        # Rebuild both lists in the current optimizer's parameter order.
        moments = {}
        for key in ("momentum", "velocity"):
            saved = state[key]
            if not isinstance(saved, dict) or saved.keys() != set(names):
                raise ValueError(f"Parameter names mismatch in {key}.")
            moments[key] = []
            for name, param in zip(names, self.parameters):
                value = saved[name]
                if not isinstance(value, np.ndarray) or value.dtype != param.data.dtype:
                    raise TypeError(f"Invalid {key} dtype for {name}.")
                if value.shape != param.data.shape:
                    raise ValueError(f"Invalid {key} shape for {name}.")
                if not np.isfinite(value).all() or (key == "velocity" and np.any(value < 0)):
                    raise ValueError(f"Invalid {key} values for {name}.")
                moments[key].append(value.copy())

        # Commit only after every group and moment has passed validation.
        for key in scalars:
            setattr(self, key, state[key])
        self.t = int(step)
        self._groups = groups
        self.weight_decays = weight_decays
        self.momentum = moments["momentum"]
        self.velocity = moments["velocity"]

    def zero_grad(self):
        for p in self.parameters:
            if p.grad is not None:
                p.grad.fill(0.0)

    def _validate_gradients(self):
        for p in self.parameters:

            if p.grad is None:
                raise ValueError("Parameter gradient is missing.")

            if p.grad.shape != p.data.shape:
                raise ValueError("Gradient shape mismatch.")

            if not np.all(np.isfinite(p.grad)):
                raise FloatingPointError("Non-finite gradient detected.")
            
    def update_mv(self):
        for i in range(len(self.momentum)):
            self.momentum[i] = self.beta1 * self.momentum[i] + (1 - self.beta1) * self.parameters[i].grad

        for i in range(len(self.velocity)):
            self.velocity[i] = (self.beta2 * self.velocity[i] +
                                (1 - self.beta2) * self.parameters[i].grad * self.parameters[i].grad)

        self.t += 1

    def step(self):
        self._validate_gradients()
        self.update_mv()

        for i in range(len(self.parameters)):

            momentum_bar = (self.momentum[i] / (1 - self.beta1 ** self.t))
            velocity_bar = (self.velocity[i] / (1 - self.beta2 ** self.t))
            
            self.parameters[i].data *= (1.0 - self.lr * self.weight_decays[i])
            self.parameters[i].data -= self.lr * momentum_bar / (np.sqrt(velocity_bar) + self.epsilon)



if __name__ == "__main__":

    import torch
    from Auto_Diff.Tensor import Tensor

    rng = np.random.default_rng(42)

    ATOL = 1e-12
    RTOL = 1e-10

    def check(name, actual, expected):
        actual = np.asarray(actual)
        expected = np.asarray(expected)

        error = np.max(np.abs(actual - expected))

        np.testing.assert_allclose(
            actual, expected,
            atol=ATOL, rtol=RTOL
        )

        print(f"[PASS] {name}: max error = {error:.3e}")

    def expect_error(name, error_type, func):
        try:
            func()
        except error_type:
            print(f"[PASS] {name}")
        else:
            raise AssertionError(f"[FAIL] {name}")

    # ==================================================
    # 1. Multi-step comparison with PyTorch
    # ==================================================

    print("\n===== Multi-step AdamW comparison =====")

    shapes = [(4, 5), (3,), (2, 3, 4)]
    initial_data = [
        rng.standard_normal(shape)
        for shape in shapes
    ]

    params = [
        Tensor(x.copy(), requires_grad=True)
        for x in initial_data
    ]

    torch_params = [
        torch.tensor(
            x.copy(),
            dtype=torch.float64,
            requires_grad=True
        )
        for x in initial_data
    ]

    lr = 0.003
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8
    wd = 0.01

    optimizer = AdamW(
        params,
        lr=lr,
        weight_decay=wd,
        beta1=beta1,
        beta2=beta2,
        epsilon=eps
    )

    torch_optimizer = torch.optim.AdamW(
        torch_params,
        lr=lr,
        betas=(beta1, beta2),
        eps=eps,
        weight_decay=wd,
        foreach=False,
        fused=False
    )

    max_param_error = 0.0
    max_m_error = 0.0
    max_v_error = 0.0

    for step in range(1, 101):

        for p, tp in zip(params, torch_params):

            grad = rng.standard_normal(p.data.shape)

            p.grad = grad.copy()
            tp.grad = torch.tensor(
                grad, dtype=torch.float64
            )

        optimizer.step()
        torch_optimizer.step()

        assert optimizer.t == step

        for i, (p, tp) in enumerate(
            zip(params, torch_params)
        ):

            state = torch_optimizer.state[tp]

            ref_param = tp.detach().numpy()
            ref_m = state["exp_avg"].numpy()
            ref_v = state["exp_avg_sq"].numpy()

            assert state["step"].item() == step

            for actual, expected in [
                (p.data, ref_param),
                (optimizer.momentum[i], ref_m),
                (optimizer.velocity[i], ref_v)
            ]:
                np.testing.assert_allclose(
                    actual, expected,
                    atol=ATOL, rtol=RTOL
                )

            max_param_error = max(
                max_param_error,
                np.max(np.abs(p.data - ref_param))
            )

            max_m_error = max(
                max_m_error,
                np.max(np.abs(
                    optimizer.momentum[i] - ref_m
                ))
            )

            max_v_error = max(
                max_v_error,
                np.max(np.abs(
                    optimizer.velocity[i] - ref_v
                ))
            )

    print("[PASS] 100 optimization steps")
    print(f"Parameter error : {max_param_error:.3e}")
    print(f"Momentum error  : {max_m_error:.3e}")
    print(f"Velocity error  : {max_v_error:.3e}")

    # ==================================================
    # 2. Pure weight decay
    # ==================================================

    print("\n===== Pure weight decay =====")

    x = rng.standard_normal((4, 5))

    p = Tensor(x.copy(), requires_grad=True)

    opt = AdamW(
        [p], lr=0.01, weight_decay=0.1
    )

    for _ in range(50):
        p.grad.fill(0.0)
        opt.step()

    expected = (1 - 0.01 * 0.1) ** 50 * x

    check("Pure weight decay", p.data, expected)

    check(
        "Zero momentum",
        opt.momentum[0],
        np.zeros_like(x)
    )

    check(
        "Zero velocity",
        opt.velocity[0],
        np.zeros_like(x)
    )

    # ==================================================
    # 3. First-step bias correction
    # ==================================================

    print("\n===== First-step bias correction =====")

    x = rng.standard_normal((3, 4))
    g = rng.standard_normal((3, 4))

    p = Tensor(x.copy(), requires_grad=True)
    p.grad = g.copy()

    opt = AdamW(
        [p],
        lr=lr,
        weight_decay=wd,
        beta1=beta1,
        beta2=beta2,
        epsilon=eps
    )

    opt.step()

    expected = (
        (1 - lr * wd) * x
        - lr * g / (np.abs(g) + eps)
    )

    check("First-step update", p.data, expected)
    check("Gradient unchanged", p.grad, g)

    # ==================================================
    # 4. Zero weight decay
    # ==================================================

    print("\n===== AdamW with zero weight decay =====")

    p = Tensor(x.copy(), requires_grad=True)

    tp = torch.tensor(
        x.copy(),
        dtype=torch.float64,
        requires_grad=True
    )

    opt = AdamW([p], weight_decay=0.0)

    torch_adam = torch.optim.Adam(
        [tp],
        lr=0.001,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
        foreach=False,
        fused=False
    )

    for _ in range(50):

        g = rng.standard_normal(x.shape)

        p.grad = g.copy()
        tp.grad = torch.tensor(g, dtype=torch.float64)

        opt.step()
        torch_adam.step()

    check(
        "AdamW(wd=0) equals Adam",
        p.data,
        tp.detach().numpy()
    )

    # ==================================================
    # 5. Zero gradient and memory reuse
    # ==================================================

    print("\n===== Zero gradient =====")

    p.grad = rng.standard_normal(p.data.shape)

    grad_id = id(p.grad)

    opt.zero_grad()

    assert id(p.grad) == grad_id

    check(
        "Gradient reset",
        p.grad,
        np.zeros_like(p.data)
    )

    print("[PASS] Gradient memory reused")

    # ==================================================
    # 6. Invalid hyperparameters and parameters
    # ==================================================

    print("\n===== Robust checks =====")

    invalid_configs = [
        {"lr": 0.0},
        {"lr": np.nan},
        {"lr": np.inf},
        {"beta1": 1.0},
        {"beta1": -0.1},
        {"beta2": 1.0},
        {"beta2": np.nan},
        {"epsilon": 0.0},
        {"epsilon": np.inf},
        {"weight_decay": -0.1},
        {"weight_decay": np.nan}
    ]

    for config in invalid_configs:
        expect_error(
            f"Invalid hyperparameter {config}",
            ValueError,
            lambda: AdamW([p], **config)
        )

    expect_error(
        "Empty parameters",
        ValueError,
        lambda: AdamW([])
    )

    expect_error(
        "Duplicate parameters",
        ValueError,
        lambda: AdamW([p, p])
    )

    frozen = Tensor(
        np.ones((2, 3)),
        requires_grad=False
    )

    expect_error(
        "Frozen parameter",
        ValueError,
        lambda: AdamW([frozen])
    )

    # ==================================================
    # 7. Invalid gradients and state preservation
    # ==================================================

    print("\n===== Invalid gradients =====")

    p1 = Tensor(
        rng.standard_normal((2, 3)),
        requires_grad=True
    )

    p2 = Tensor(
        rng.standard_normal((3,)),
        requires_grad=True
    )

    opt = AdamW([p1, p2])

    p1.grad = rng.standard_normal(p1.data.shape)
    p2.grad = rng.standard_normal(p2.data.shape)

    # Initialize nonzero optimizer states.
    opt.step()

    old_data = [
        p.data.copy() for p in opt.parameters
    ]

    old_m = [
        m.copy() for m in opt.momentum
    ]

    old_v = [
        v.copy() for v in opt.velocity
    ]

    old_t = opt.t

    invalid_gradients = [
        ("Missing gradient", None, ValueError),
        ("Wrong shape", np.zeros((1,)), ValueError),
        (
            "NaN gradient",
            np.full(p2.data.shape, np.nan),
            FloatingPointError
        ),
        (
            "Inf gradient",
            np.full(p2.data.shape, np.inf),
            FloatingPointError
        )
    ]

    for name, grad, error_type in invalid_gradients:

        p2.grad = grad

        expect_error(name, error_type, opt.step)

        assert opt.t == old_t

        for i, p in enumerate(opt.parameters):

            np.testing.assert_array_equal(
                p.data, old_data[i]
            )

            np.testing.assert_array_equal(
                opt.momentum[i], old_m[i]
            )

            np.testing.assert_array_equal(
                opt.velocity[i], old_v[i]
            )

        print("[PASS] Optimizer state preserved")

    print("\n" + "=" * 50)
    print("ALL ADAMW TESTS PASSED")
    print("=" * 50)