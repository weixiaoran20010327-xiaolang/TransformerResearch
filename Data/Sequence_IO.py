from pathlib import Path

import numpy as np


def save_sequences(path, sequences):
    sequences = [np.asarray(seq, dtype=np.int64) for seq in sequences]

    if any(seq.ndim != 1 for seq in sequences):
        raise ValueError("Each sequence must be one-dimensional.")

    tokens = np.concatenate(sequences) if sequences else np.empty(0, dtype=np.int64)

    offsets = np.zeros(len(sequences) + 1, dtype=np.int64)
    np.cumsum([len(seq) for seq in sequences], dtype=np.int64, out=offsets[1:])

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, tokens=tokens, offsets=offsets)

def load_sequences(path):
    with np.load(path, allow_pickle=False) as data:
        tokens = data["tokens"]
        offsets = data["offsets"]

    for name, array in (("tokens", tokens), ("offsets", offsets)):
        if array.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional.")

        if not np.issubdtype(array.dtype, np.integer):
            raise TypeError(f"{name} must contain integers.")

    if len(offsets) == 0 or offsets[0] != 0:
        raise ValueError("offsets must be non-empty and start at zero.")

    if offsets[-1] != len(tokens):
        raise ValueError("The last offset must equal the number of tokens.")

    if np.any(offsets[1:] < offsets[:-1]):
        raise ValueError("offsets must be non-decreasing.")

    return [
        tokens[start:end]
        for start, end in zip(offsets[:-1], offsets[1:])
    ]
