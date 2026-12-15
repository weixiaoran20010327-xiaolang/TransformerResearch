import numpy as np
from numbers import Integral


class Language_Model_Dataset:

    def __init__(self, token_ids, seq_len, stride=1):

        if isinstance(seq_len, bool) or not isinstance(seq_len, Integral):
            raise TypeError("seq_len must be an integer.")

        if isinstance(stride, bool) or not isinstance(stride, Integral):
            raise TypeError("stride must be an integer.")

        if seq_len <= 0 or stride <= 0:
            raise ValueError("seq_len and stride must be positive.")

        self.token_ids = np.array(token_ids, copy=True)

        if self.token_ids.ndim != 1:
            raise ValueError("token_ids must be one-dimensional.")

        if len(self.token_ids) <= seq_len:
            raise ValueError("Corpus length must exceed seq_len.")

        if not np.issubdtype(self.token_ids.dtype, np.integer):
            raise TypeError("Token IDs must be integers.")

        if np.any(self.token_ids < 0):
            raise ValueError("Token IDs must be non-negative.")

        self.seq_len = seq_len
        self.stride = stride

        self._starts = range(
            0, len(self.token_ids) - seq_len, stride
        )

        self.num_samples = len(self._starts)

    def __getitem__(self, idx):

        if isinstance(idx, bool) or not isinstance(idx, Integral):
            raise TypeError("Sample index must be an integer.")

        if not 0 <= idx < self.num_samples:
            raise IndexError("Sample index out of bounds.")

        start = self._starts[idx]
        end = start + self.seq_len

        x = self.token_ids[start:end]
        y = self.token_ids[start + 1:end + 1]

        return x, y

    def __len__(self):
        return self.num_samples





if __name__ == "__main__":

    def check(condition, name):
        assert condition, f"[FAIL] {name}"
        print(f"[PASS] {name}")

    def expect_error(func, error_type, name):
        try:
            func()
        except error_type:
            print(f"[PASS] {name}")
        else:
            raise AssertionError(f"[FAIL] {name}")

    print("=" * 60)
    print("Language Model Dataset Tests")
    print("=" * 60)

    # 1. Basic dataset construction
    token_ids = np.arange(12)
    dataset = Language_Model_Dataset(
        token_ids, seq_len=4, stride=1
    )

    check(len(dataset) == 8, "Dataset length")
    check(dataset.seq_len == 4, "Sequence length")
    check(dataset.stride == 1, "Stride")

    # 2. First sample
    x, y = dataset[0]

    check(
        np.array_equal(x, [0, 1, 2, 3]),
        "First sample input"
    )

    check(
        np.array_equal(y, [1, 2, 3, 4]),
        "First sample target"
    )

    # 3. Last sample
    x, y = dataset[len(dataset) - 1]

    check(
        np.array_equal(x, [7, 8, 9, 10]),
        "Last sample input"
    )

    check(
        np.array_equal(y, [8, 9, 10, 11]),
        "Last sample target"
    )

    # 4. Stride correctness
    dataset = Language_Model_Dataset(
        token_ids, seq_len=4, stride=3
    )

    check(len(dataset) == 3, "Strided dataset length")

    check(
        list(dataset._starts) == [0, 3, 6],
        "Strided starting positions"
    )

    x, y = dataset[1]

    check(
        np.array_equal(x, [3, 4, 5, 6]),
        "Strided sample input"
    )

    check(
        np.array_equal(y, [4, 5, 6, 7]),
        "Strided sample target"
    )

    # 5. Exhaustive window verification
    for N in range(2, 31):
        for T in range(1, N):
            for r in range(1, N + 2):

                corpus = np.arange(N)

                ds = Language_Model_Dataset(
                    corpus, seq_len=T, stride=r
                )

                expected_length = (N - T - 1) // r + 1

                assert len(ds) == expected_length

                for k in range(len(ds)):

                    x, y = ds[k]
                    start = k * r

                    assert x.shape == (T,)
                    assert y.shape == (T,)

                    assert np.array_equal(
                        x, corpus[start:start + T]
                    )

                    assert np.array_equal(
                        y, corpus[start + 1:start + T + 1]
                    )

    print("[PASS] Exhaustive sliding-window verification")

    # 6. Next-token alignment
    dataset = Language_Model_Dataset(
        token_ids, seq_len=4, stride=1
    )

    check(
        all(
            np.array_equal(
                dataset[k][0][1:],
                dataset[k][1][:-1]
            )
            for k in range(len(dataset))
        ),
        "Next-token alignment"
    )

    # 7. Boundary cases
    single = Language_Model_Dataset(
        [0, 1, 2, 3, 4], seq_len=4
    )

    check(len(single) == 1, "Single-sample dataset")

    unit = Language_Model_Dataset(
        [0, 1, 2], seq_len=1
    )

    x, y = unit[0]

    check(
        np.array_equal(x, [0])
        and np.array_equal(y, [1]),
        "Unit sequence length"
    )

    large_stride = Language_Model_Dataset(
        token_ids, seq_len=4, stride=100
    )

    check(
        len(large_stride) == 1,
        "Stride larger than corpus"
    )

    # 8. List and NumPy compatibility
    list_dataset = Language_Model_Dataset(
        [0, 1, 2, 3, 4], seq_len=2
    )

    check(
        isinstance(list_dataset.token_ids, np.ndarray),
        "Python list conversion"
    )

    numpy_dataset = Language_Model_Dataset(
        np.arange(10, dtype=np.int32),
        seq_len=np.int64(3),
        stride=np.int64(2)
    )

    x, y = numpy_dataset[np.int64(1)]

    check(
        np.array_equal(x, [2, 3, 4])
        and np.array_equal(y, [3, 4, 5]),
        "NumPy integer compatibility"
    )

    # 9. Dataset ownership
    original = np.arange(10)

    dataset = Language_Model_Dataset(
        original, seq_len=4
    )

    check(
        not np.shares_memory(original, dataset.token_ids),
        "Independent corpus ownership"
    )

    original[0] = 999

    check(
        dataset.token_ids[0] == 0,
        "External mutation isolation"
    )

    # 10. Sample view semantics
    x, y = dataset[0]

    check(
        np.shares_memory(x, dataset.token_ids),
        "Input view semantics"
    )

    check(
        np.shares_memory(y, dataset.token_ids),
        "Target view semantics"
    )

    check(
        np.shares_memory(x, y),
        "Overlapping input and target memory"
    )

    x[1] = 999

    check(
        dataset.token_ids[1] == 999 and y[0] == 999,
        "Shared-memory mutation behavior"
    )

    # Restore the corpus
    x[1] = 1

    # 11. Batch memory isolation
    x1, y1 = dataset[0]
    x2, y2 = dataset[1]

    X = np.stack([x1, x2], axis=0)
    Y = np.stack([y1, y2], axis=0)

    check(
        X.shape == (2, 4) and Y.shape == (2, 4),
        "Batch shape"
    )

    check(
        not np.shares_memory(X, dataset.token_ids)
        and not np.shares_memory(Y, dataset.token_ids),
        "Batch memory isolation"
    )

    X[0, 1] = 999

    check(
        dataset.token_ids[1] == 1
        and X[1, 0] == 1
        and Y[0, 0] == 1,
        "Batch mutation isolation"
    )

    # 12. Invalid sequence lengths
    for value in [0, -1]:
        expect_error(
            lambda: Language_Model_Dataset(token_ids, value),
            ValueError,
            f"Reject seq_len={value}"
        )

    for value in [2.5, True, "4"]:
        expect_error(
            lambda: Language_Model_Dataset(token_ids, value),
            TypeError,
            f"Reject seq_len={value!r}"
        )

    # 13. Invalid strides
    for value in [0, -1]:
        expect_error(
            lambda: Language_Model_Dataset(
                token_ids, 4, value
            ),
            ValueError,
            f"Reject stride={value}"
        )

    for value in [1.5, True, "2"]:
        expect_error(
            lambda: Language_Model_Dataset(
                token_ids, 4, value
            ),
            TypeError,
            f"Reject stride={value!r}"
        )

    # 14. Invalid corpus
    expect_error(
        lambda: Language_Model_Dataset([], 1),
        ValueError,
        "Reject empty corpus"
    )

    expect_error(
        lambda: Language_Model_Dataset([0, 1], 2),
        ValueError,
        "Reject insufficient corpus length"
    )

    expect_error(
        lambda: Language_Model_Dataset(
            np.zeros((3, 4), dtype=int), 2
        ),
        ValueError,
        "Reject multidimensional corpus"
    )

    expect_error(
        lambda: Language_Model_Dataset([0.0, 1.0, 2.0], 1),
        TypeError,
        "Reject floating-point token IDs"
    )

    expect_error(
        lambda: Language_Model_Dataset([True, False], 1),
        TypeError,
        "Reject boolean token IDs"
    )

    expect_error(
        lambda: Language_Model_Dataset([0, -1, 2], 1),
        ValueError,
        "Reject negative token IDs"
    )

    # 15. Invalid sample indices
    for idx in [-1, len(dataset), len(dataset) + 1]:
        expect_error(
            lambda: dataset[idx],
            IndexError,
            f"Reject sample index={idx}"
        )

    for idx in [1.5, True, "1"]:
        expect_error(
            lambda: dataset[idx],
            TypeError,
            f"Reject sample index={idx!r}"
        )

    print("=" * 60)
    print("ALL LANGUAGE MODEL DATASET TESTS PASSED")
    print("=" * 60)