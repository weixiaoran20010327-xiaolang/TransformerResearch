import numpy as np
from numbers import Integral


def pad_collate(samples, *, pad_id):
    if isinstance(pad_id, bool) or not isinstance(pad_id, Integral):
        raise TypeError("pad_id must be an integer.")

    if pad_id < 0:
        raise ValueError("pad_id must be non-negative.")

    if len(samples) == 0:
        raise ValueError("samples must not be empty.")

    max_len = 0
    for inputs, targets in samples:
        if np.ndim(inputs) != 1 or np.ndim(targets) != 1:
            raise ValueError("Inputs and targets must be one-dimensional.")

        if len(inputs) != len(targets):
            raise ValueError("Inputs and targets must have the same length.")

        max_len = max(max_len, len(inputs))

    if len(inputs) == 0:
        raise ValueError("Sequences must not be empty.")

    shape = (len(samples), max_len)
    X = np.full(shape, pad_id, dtype=np.int64)
    Y = np.full(shape, pad_id, dtype=np.int64)

    for i, (inputs, targets) in enumerate(samples):
        X[i, :len(inputs)] = inputs
        Y[i, :len(targets)] = targets

    return X, Y
