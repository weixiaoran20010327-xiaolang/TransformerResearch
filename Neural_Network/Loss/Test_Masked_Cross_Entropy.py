"""Run from the repository root with python -m Neural_Network.Loss.Test_Masked_Cross_Entropy"""
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from Auto_Diff.Tensor import Tensor
from Neural_Network.Loss.Cross_Entropy_Loss import Cross_Entropy_Loss


class MaskedCrossEntropyTests(unittest.TestCase):
    def setUp(self):
        self.ce = Cross_Entropy_Loss()
        self.rng = np.random.default_rng(42)
        self.z = self.rng.normal(size=(3, 5, 7))
        self.y = self.rng.integers(0, 6, size=(3, 5))
        self.y[0, 2:] = 6
        self.y[1, 4:] = 6

    def close(self, actual, expected):
        self.assertEqual(np.shape(actual), np.shape(expected))
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-8, equal_nan=False)

    def compare(self, data, labels, ignore=None, scale=1.0):
        original = labels.copy()
        x = Tensor(data.copy(), requires_grad=True)
        options = {} if ignore is None else {"ignore_index": int(ignore)}
        loss = self.ce.forward(x, labels, **options)
        loss.backward(cotangent=np.asarray(scale))

        z = torch.tensor(data, dtype=torch.float64, requires_grad=True)
        y = torch.tensor(labels, dtype=torch.long)
        # 两种布局都保留原始 z 作为叶子，梯度形状仍为 (B, T, M)。
        flat = F.cross_entropy(z.reshape(-1, z.shape[-1]), y.reshape(-1), **options)
        channels = F.cross_entropy(z.transpose(1, 2), y, **options)
        g_flat, = torch.autograd.grad(scale * flat, z)
        g_channels, = torch.autograd.grad(scale * channels, z)
        self.close(flat.item(), channels.item())
        self.close(g_flat.numpy(), g_channels.numpy())
        self.close(loss.data, flat.item())
        self.close(x.grad, g_flat.numpy())
        self.close(x.grad.sum(axis=-1), np.zeros_like(labels))
        if ignore is not None:
            self.assertTrue(np.all(x.grad[labels == ignore] == 0))
        np.testing.assert_array_equal(x.data, data)
        np.testing.assert_array_equal(labels, original)
        return x, loss

    def test_unmasked(self):
        self.compare(self.z, self.y)

    def test_pad_positions_and_pad_class(self):
        x, _ = self.compare(self.z, self.y, 6)
        self.assertTrue(np.all(x.grad[self.y != 6, 6] > 0))

    def test_random_mask_and_negative_sentinel(self):
        labels = self.y.copy()
        labels[self.rng.random(labels.shape) < 0.5] = -100
        labels[0, 0], labels[0, 1] = -100, 1
        self.compare(self.z, labels, -100)

    def test_single_valid_target(self):
        y = np.full_like(self.y, -100)
        y[2, 1] = 0
        self.compare(self.z, y, -100)

    def test_extreme_logits(self):
        self.compare(1000 * self.z, self.y, 6)

    def test_upstream_and_accumulation(self):
        x, loss = self.compare(self.z, self.y, 6, scale=-2.5)
        first = x.grad.copy()
        loss.backward()
        self.close(x.grad, first * (1 - 1 / 2.5))

    def test_uniform_and_frozen(self):
        loss = self.ce.forward(np.zeros_like(self.z), self.y, ignore_index=6)
        self.assertFalse(loss.requires_grad)
        self.close(loss.data, np.log(7))

    def test_all_ignored_raises(self):
        # 本项目规定没有有效目标时抛异常。
        for pad in (-100, 6):
            with self.subTest(pad=pad), self.assertRaises(ValueError):
                self.ce.forward(self.z, np.full_like(self.y, pad), ignore_index=pad)

    def test_bad_targets(self):
        for value in (-1, 7):
            y = self.y.copy()
            y[0, 0] = value
            with self.subTest(value=value), self.assertRaises(IndexError):
                self.ce.forward(self.z, y, ignore_index=6)
        with self.assertRaises(TypeError):
            self.ce.forward(self.z, self.y.astype(float))
        with self.assertRaises(ValueError):
            self.ce.forward(self.z, self.y[:, :-1])

    def test_ignore_index_type(self):
        for invalid in (True, 1.5, "6"):
            with self.subTest(invalid=invalid), self.assertRaises(TypeError):
                self.ce.forward(self.z, self.y, ignore_index=invalid)


if __name__ == "__main__":
    unittest.main(verbosity=2)
