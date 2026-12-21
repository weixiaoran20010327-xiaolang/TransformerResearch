import copy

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
        collate_fn=None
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

        if collate_fn is not None and not callable(collate_fn):
            raise TypeError("collate_fn must be callable.")

        self.collate_fn = collate_fn
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)

        self.rng = np.random.default_rng(seed)

    def state_dict(self):
        return {"rng_state": copy.deepcopy(self.rng.bit_generator.state)}

    def load_state_dict(self, state):
        self.rng.bit_generator.state = copy.deepcopy(state["rng_state"])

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
            if self.collate_fn is None:
                x, y = zip(*samples)
                batch = np.stack(x), np.stack(y)
            else:
                batch = self.collate_fn(samples)

            yield batch
