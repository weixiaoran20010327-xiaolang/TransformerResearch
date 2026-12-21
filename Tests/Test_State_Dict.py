import unittest
from copy import deepcopy

import numpy as np

from Neural_Network.Loss.Cross_Entropy_Loss import Cross_Entropy_Loss
from Neural_Network.Optimizers.AdamW import AdamW
from Neural_Network.Transformer.Transformer_Model import Transformer_Model


def build_model():
    return Transformer_Model(
        vocab_size=13, max_seq_len=8, num_layers=2, d_model=8,
        num_heads=2, d_k=4, d_v=4, d_ff=16
    )


def build_optimizer(model):
    return AdamW(
        model.parameter_groups(weight_decay=0.03),
        lr=0.002, weight_decay=0.04, beta1=0.8, beta2=0.97, epsilon=1e-7
    )


def train_steps(model, optimizer, batches):
    criterion = Cross_Entropy_Loss()
    losses = []
    for batch in batches:
        optimizer.zero_grad()
        logits = model.forward(batch[:, :-1])
        loss = criterion.forward(logits, batch[:, 1:], ignore_index=0)
        losses.append(float(loss.data))
        loss.backward()
        optimizer.step()
    return losses


class TestStateDict(unittest.TestCase):

    def setUp(self):
        rng_state = np.random.get_state()
        self.addCleanup(np.random.set_state, rng_state)
        np.random.seed(42)
        self.model = build_model()
        self.named = self.model.named_parameters()
        self.batches = np.random.default_rng(123).integers(0, 13, (10, 3, 7))

    def assert_arrays_close(self, left, right):
        self.assertEqual(left.keys(), right.keys())
        error = 0.0
        for name, value in left.items():
            np.testing.assert_allclose(value, right[name], atol=1e-12, rtol=1e-12,
                                       err_msg=name)
            error = max(error, float(np.max(np.abs(value - right[name]))))
        return error

    def test_model_snapshot(self):
        model = self.model
        self.assertEqual(len(self.named), 28)
        self.assertEqual(set(map(id, self.named.values())), set(map(id, model.parameters())))
        self.assertIs(self.named["transformer_stack.blocks.0.MHA.W_Q"],
                      model.transformer_stack.blocks[0].MHA.W_Q)
        model.token_embedding.E.requires_grad = False
        self.assertEqual(len(model.parameters()), 27)
        arrays = {k: p.data for k, p in self.named.items()}
        inputs = self.batches[0]
        logits = model.forward(inputs).data
        state = model.state_dict()
        for name, param in self.named.items():
            self.assertFalse(np.shares_memory(param.data, state[name]))
            param.data.fill(0)
        model.load_state_dict(state)
        for name, param in model.named_parameters().items():
            self.assertIs(param, self.named[name])
            self.assertIs(param.data, arrays[name])
            np.testing.assert_array_equal(param.data, state[name])
        self.assertIs(model.lm_head.embedding_weight, model.token_embedding.E)
        self.assertFalse(model.token_embedding.E.requires_grad)
        np.testing.assert_array_equal(model.forward(inputs).data, logits)

    def test_invalid_model_state(self):
        before = self.model.state_dict()
        other = build_model().state_dict()
        last = next(reversed(other))
        for invalid in (
            {k: v for k, v in other.items() if k != last},
            dict(other, extra=np.zeros(1)),
            {**other, last: np.zeros(1)},
            {**other, last: other[last].astype(np.float32)},
        ):
            with self.assertRaises((TypeError, ValueError)):
                self.model.load_state_dict(invalid)
            np.testing.assert_equal(self.model.state_dict(), before)

    def test_before_first_step_and_frozen_parameter(self):
        self.model.token_embedding.E.requires_grad = False
        source = build_optimizer(self.model)
        state = source.state_dict(self.named)
        self.assertNotIn("token_embedding.E", state["momentum"])
        target = AdamW(self.model.parameter_groups(0.5))
        train_steps(self.model, target, self.batches[:1])
        target.load_state_dict(state, self.named)
        self.assertEqual(target.t, 0)
        np.testing.assert_equal(target.state_dict(self.named), state)
        for param, m, v in zip(target.parameters, target.momentum, target.velocity):
            self.assertFalse(np.shares_memory(m, v))
            np.testing.assert_array_equal(m, np.zeros_like(param.data))
            np.testing.assert_array_equal(v, np.zeros_like(param.data))

    def test_snapshot_independence_and_equal_decay_groups(self):
        params = self.model.parameters()
        groups = [{"params": params[:2]}, {"params": params[2:]}]
        source = AdamW(groups)
        train_steps(self.model, source, self.batches[:1])
        state = source.state_dict(self.named)
        self.assertEqual(len(state["param_groups"]), 2)
        target = AdamW(groups)
        target.load_state_dict(state, self.named)
        before = deepcopy(state)
        for optimizer in (source, target):
            optimizer.momentum[0].fill(1)
            optimizer.velocity[0].fill(2)
        np.testing.assert_equal(state, before)
        flat = AdamW(params)
        flat.load_state_dict(flat.state_dict(self.named), self.named)
        with self.assertRaises(ValueError):
            flat.load_state_dict(state, self.named)

    def test_invalid_optimizer_state_is_atomic(self):
        source = build_optimizer(self.model)
        train_steps(self.model, source, self.batches[:2])
        state = source.state_dict(self.named)
        target = AdamW(self.model.parameter_groups(0.5))
        train_steps(self.model, target, self.batches[2:3])
        before = target.state_dict(self.named)

        def reject(bad, named=self.named):
            with self.assertRaises((ValueError, TypeError)):
                target.load_state_dict(bad, named)
            np.testing.assert_equal(target.state_dict(self.named), before)

        for key, value in (("lr", 0), ("lr", np.inf), ("beta1", 1), ("beta2", -1),
                           ("epsilon", np.nan), ("weight_decay", -1),
                           ("t", True), ("t", -1), ("t", 1.5)):
            with self.subTest(key=key, value=value):
                reject({**state, key: value})
        reject(state, dict(self.named, alias=self.model.token_embedding.E))
        reject(state, {})
        for key in ("momentum", "velocity"):
            values = state[key]
            last = next(reversed(values))
            reject({**state, key: dict(values, extra=np.zeros(1))})
            reject({**state, key: {k: v for k, v in values.items() if k != last}})
            for bad in (np.zeros(1), values[last].astype(np.float32)):
                reject({**state, key: {**values, last: bad}})
        bad = deepcopy(state)
        bad["param_groups"][1]["weight_decay"] = -1
        reject(bad)
        bad = deepcopy(state)
        first, second = [g["params"] for g in bad["param_groups"]]
        first[0], second[0] = second[0], first[0]
        reject(bad)
        bad = deepcopy(state)
        names = bad["param_groups"][0]["params"]
        names[0] = names[1]
        reject(bad)

    def test_resume_after_five_steps(self):
        initial = self.model.state_dict()
        continuous = build_optimizer(self.model)
        losses_a = train_steps(self.model, continuous, self.batches)

        model = build_model()
        model.load_state_dict(initial)
        optimizer = build_optimizer(model)
        losses_b = train_steps(model, optimizer, self.batches[:5])
        weights = model.state_dict()
        saved = optimizer.state_dict(model.named_parameters())
        self.assertEqual(saved["t"], 5)

        resumed = build_model()
        groups = resumed.parameter_groups(weight_decay=0.9)
        attention = resumed.transformer_stack.blocks[0].MHA
        params = groups[0]["params"]
        i, j = params.index(attention.W_Q), params.index(attention.W_K)
        self.assertEqual(params[i].data.shape, params[j].data.shape)
        params[i], params[j] = params[j], params[i]
        restored = AdamW(groups)
        resumed.load_state_dict(weights)
        restored.load_state_dict(saved, resumed.named_parameters())
        self.assertIs(restored.parameters[i], attention.W_K)
        np.testing.assert_equal(resumed.state_dict(), weights)
        loaded = restored.state_dict(resumed.named_parameters())
        for key in ("momentum", "velocity"):
            np.testing.assert_equal(loaded[key], saved[key])
        np.testing.assert_array_equal(
            restored.momentum[i], saved["momentum"]["transformer_stack.blocks.0.MHA.W_K"]
        )
        losses_b.extend(train_steps(resumed, restored, self.batches[5:]))

        a = continuous.state_dict(self.named)
        b = restored.state_dict(resumed.named_parameters())
        self.assertEqual(a["t"], 10)
        for key in ("t", "lr", "beta1", "beta2", "epsilon", "weight_decay"):
            self.assertEqual(a[key], b[key])
        for state in (a, b):
            for group in state["param_groups"]:
                group["params"].sort()
        self.assertEqual(a["param_groups"], b["param_groups"])
        np.testing.assert_allclose(losses_a, losses_b, atol=1e-12, rtol=1e-12)
        errors = {
            "loss": np.max(np.abs(np.subtract(losses_a, losses_b))),
            "parameters": self.assert_arrays_close(self.model.state_dict(), resumed.state_dict()),
            "momentum": self.assert_arrays_close(a["momentum"], b["momentum"]),
            "velocity": self.assert_arrays_close(a["velocity"], b["velocity"]),
        }
        for key, error in errors.items():
            print(f"Max absolute error ({key}) = {error:.3e}")


if __name__ == "__main__":
    unittest.main()
