import numpy as np
from numbers import Integral


class Sequence_Dataset:

    def __init__(self, sequences, max_seq_len=128):

        if isinstance(max_seq_len, bool) or not isinstance(max_seq_len, Integral):
            raise TypeError("max_seq_len must be an integer.")

        if max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive.")

        self.max_seq_len = int(max_seq_len)
        self.sequences = []
        self._samples = []

        for sequence_index, sequence in enumerate(sequences):
            token_ids = np.array(sequence, copy=True)

            if token_ids.ndim != 1:
                raise ValueError("Each sequence must be one-dimensional.")

            if len(token_ids) < 2:
                raise ValueError("Each sequence must contain at least two tokens.")

            if not np.issubdtype(token_ids.dtype, np.integer):
                raise TypeError("Token IDs must be integers.")

            if np.any(token_ids < 0):
                raise ValueError("Token IDs must be non-negative.")
            
            token_ids.setflags(write=False)
            self.sequences.append(token_ids)

            num_pairs = len(token_ids) - 1
            for start in range(0, num_pairs, self.max_seq_len):
                end = min(start + self.max_seq_len, num_pairs)
                self._samples.append((sequence_index, start, end))

        if not self.sequences:
            raise ValueError("sequences must not be empty.")

    def __getitem__(self, idx):

        if isinstance(idx, bool) or not isinstance(idx, Integral):
            raise TypeError("Sample index must be an integer.")

        if not 0 <= idx < len(self):
            raise IndexError("Sample index out of bounds.")

        sequence_index, start, end = self._samples[idx]
        token_ids = self.sequences[sequence_index]

        x = token_ids[start:end]
        y = token_ids[start + 1:end + 1]

        return x, y

    def __len__(self):
        return len(self._samples)
