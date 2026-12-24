import numpy as np
from Auto_Diff.Tensor import Tensor

from numbers import Integral

class Cross_Entropy_Loss:

    def forward(self, logits, targets, ignore_index=None):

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

        if ignore_index is not None:
            if isinstance(ignore_index, bool) or not isinstance(ignore_index, Integral):
                raise TypeError("ignore_index must be an integer.")

        if ignore_index is None:
            valid_mask = np.ones_like(targets, dtype=bool)
        else:
            valid_mask = targets != ignore_index

        num_valid = np.count_nonzero(valid_mask)
        if num_valid == 0:
            raise ValueError("No valid targets for cross entropy.")

        valid_targets = targets[valid_mask]
        if np.any(valid_targets < 0) or np.any(valid_targets >= M):
            raise IndexError("Target indices are out of bounds.")

        shifted_logits = logits.data[valid_mask]
        shifted_logits -= shifted_logits.max(axis=-1, keepdims=True)

        target_indices = (np.arange(num_valid), valid_targets)
        target_logits = shifted_logits[target_indices]

        exp_logits = np.exp(shifted_logits, out=shifted_logits)
        partition = exp_logits.sum(axis=-1, keepdims=True)
        loss = (np.log(partition[..., 0]) - target_logits).mean()

        out = Tensor(loss, (logits,), _op="cross_entropy", requires_grad=Tensor._requires_grad(logits))
        if out.requires_grad:
            exp_logits /= partition
            exp_logits[target_indices] -= 1.0

            local_grad = exp_logits

            def _backward(out_grad):
                logits.grad[valid_mask] += local_grad * (out_grad / num_valid)

            out._backward = _backward

        return out





