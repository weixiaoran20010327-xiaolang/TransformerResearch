import numpy as np
from numbers import Integral


class DataLoader:

    def __init__(
        self,
        dataset,
        batch_size,
        shuffle=True,
        drop_last=False,
        seed=None,
        pad_id=None
    ):
        # Validate dataset interface
        if not hasattr(dataset, "__len__") or not hasattr(dataset, "__getitem__"):
            raise TypeError(
                "Dataset must support __len__ and __getitem__."
            )

        # Validate batch size
        if isinstance(batch_size, bool) or not isinstance(batch_size, Integral):
            raise TypeError("batch_size must be an integer.")

        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        # Validate boolean flags
        if not isinstance(shuffle, (bool, np.bool_)):
            raise TypeError("shuffle must be a boolean.")

        if not isinstance(drop_last, (bool, np.bool_)):
            raise TypeError("drop_last must be a boolean.")

        if pad_id is not None:
            if isinstance(pad_id, bool) or not isinstance(pad_id, Integral):
                raise TypeError("pad_id must be an integer.")
            if pad_id < 0:
                raise ValueError("pad_id must be non-negative.")

        self.pad_id = pad_id
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)

        # Initialize independent random number generator
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        batches, remainder = divmod(len(self.dataset), self.batch_size)
        if remainder and not self.drop_last:
            batches += 1
        return batches

    def __iter__(self):
        indices = np.arange(len(self.dataset))

        if self.shuffle:
            self.rng.shuffle(indices)

        for start in range(0, len(indices), self.batch_size):
            batch_indices = indices[start:start + self.batch_size]

            if self.drop_last and len(batch_indices) < self.batch_size:
                break

            samples = [self.dataset[idx] for idx in batch_indices]
            x, y = zip(*samples)
            if self.pad_id is None:
                yield np.stack(x), np.stack(y)
                continue

            width = max(len(row) for row in x)
            shape = (len(samples), width)
            X = np.full(shape, self.pad_id, dtype=np.int64)
            Y = np.full(shape, self.pad_id, dtype=np.int64)
            for i, (inputs, targets) in enumerate(samples):
                X[i, :len(inputs)] = inputs
                Y[i, :len(targets)] = targets

            yield X, Y
