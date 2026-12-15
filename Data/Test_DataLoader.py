import numpy as np

from Data.Language_Model_Dataset import Language_Model_Dataset
from Data.DataLoader import DataLoader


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


def collect_order(loader):
    return [
        int(idx)
        for X, Y in loader
        for idx in X[:, 0]
    ]


if __name__ == "__main__":

    print("=" * 60)
    print("DataLoader Tests")
    print("=" * 60)

    # ==================================================
    # 1. Basic construction
    # ==================================================

    dataset = Language_Model_Dataset(
        np.arange(14), seq_len=4
    )

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False
    )

    check(len(dataset) == 10, "Dataset length")
    check(len(loader) == 3, "DataLoader length")

    batches = list(loader)

    check(len(batches) == 3, "Actual batch count")

    check(
        [X.shape for X, Y in batches]
        == [(4, 4), (4, 4), (2, 4)],
        "Batch shapes"
    )

    check(
        all(X.shape == Y.shape for X, Y in batches),
        "Input-target shape consistency"
    )

    # ==================================================
    # 2. Sequential sampling
    # ==================================================

    check(
        collect_order(loader) == list(range(10)),
        "Sequential sample order"
    )

    check(
        all(
            np.array_equal(X + 1, Y)
            for X, Y in loader
        ),
        "Input-target alignment"
    )

    check(
        all(
            np.issubdtype(X.dtype, np.integer)
            and np.issubdtype(Y.dtype, np.integer)
            for X, Y in loader
        ),
        "Integer batch dtype"
    )

    # ==================================================
    # 3. Drop last
    # ==================================================

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        drop_last=True
    )

    check(len(loader) == 2, "Drop-last length")

    check(
        len(list(loader)) == 2,
        "Drop-last actual batch count"
    )

    check(
        collect_order(loader) == list(range(8)),
        "Drop-last sample order"
    )

    check(
        all(X.shape == (4, 4) for X, Y in loader),
        "Drop-last batch shapes"
    )

    # ==================================================
    # 4. Boundary cases
    # ==================================================

    loader = DataLoader(
        dataset, batch_size=1, shuffle=False
    )

    check(len(loader) == 10, "Unit batch size")

    loader = DataLoader(
        dataset, batch_size=10, shuffle=False
    )

    check(
        len(loader) == 1
        and next(iter(loader))[0].shape == (10, 4),
        "Full-batch loading"
    )

    loader = DataLoader(
        dataset, batch_size=100, shuffle=False
    )

    check(
        len(loader) == 1
        and next(iter(loader))[0].shape == (10, 4),
        "Batch size larger than dataset"
    )

    loader = DataLoader(
        dataset,
        batch_size=100,
        drop_last=True
    )

    check(
        len(loader) == 0 and list(loader) == [],
        "Zero batches with drop_last"
    )

    loader = DataLoader([], batch_size=4)

    check(
        len(loader) == 0 and list(loader) == [],
        "Empty dataset"
    )

    # ==================================================
    # 5. Exhaustive batch partition verification
    # ==================================================

    for K in range(1, 31):

        ds = Language_Model_Dataset(
            np.arange(K + 4), seq_len=4
        )

        for B in range(1, 35):
            for drop_last in [False, True]:

                loader = DataLoader(
                    ds,
                    batch_size=B,
                    shuffle=False,
                    drop_last=drop_last
                )

                expected_batches = (
                    K // B if drop_last
                    else (K + B - 1) // B
                )

                expected_samples = (
                    (K // B) * B if drop_last
                    else K
                )

                batches = list(loader)

                assert len(loader) == expected_batches
                assert len(batches) == expected_batches

                assert sum(
                    X.shape[0] for X, Y in batches
                ) == expected_samples

                order = [
                    int(idx)
                    for X, Y in batches
                    for idx in X[:, 0]
                ]

                assert order == list(range(expected_samples))

                for X, Y in batches:
                    assert X.shape == Y.shape
                    assert X.shape[1] == 4
                    assert 1 <= X.shape[0] <= B

                    if drop_last:
                        assert X.shape[0] == B

    print("[PASS] Exhaustive batch partition verification")

    # ==================================================
    # 6. Shuffle without replacement
    # ==================================================

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        seed=42
    )

    for epoch in range(10):

        order = collect_order(loader)

        assert len(order) == len(dataset)
        assert len(set(order)) == len(dataset)
        assert sorted(order) == list(range(len(dataset)))

    print("[PASS] Shuffle without replacement")

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        drop_last=True,
        seed=42
    )

    for epoch in range(10):

        order = collect_order(loader)

        assert len(order) == 8
        assert len(set(order)) == 8
        assert set(order).issubset(range(10))

    print("[PASS] Shuffled drop-last sampling")

    # ==================================================
    # 7. Random seed reproducibility
    # ==================================================

    loader1 = DataLoader(
        dataset, batch_size=4, seed=42
    )

    loader2 = DataLoader(
        dataset, batch_size=4, seed=42
    )

    for epoch in range(10):

        order1 = collect_order(loader1)
        order2 = collect_order(loader2)

        assert order1 == order2

    print("[PASS] Multi-epoch seed reproducibility")

    # ==================================================
    # 8. RNG state progression
    # ==================================================

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        seed=42
    )

    reference_rng = np.random.default_rng(42)

    for epoch in range(10):

        expected = np.arange(len(dataset))
        reference_rng.shuffle(expected)

        actual = collect_order(loader)

        assert actual == expected.tolist()

    print("[PASS] RNG state progression")

    # ==================================================
    # 9. Global RNG isolation
    # ==================================================

    loader1 = DataLoader(
        dataset, batch_size=4, seed=42
    )

    loader2 = DataLoader(
        dataset, batch_size=4, seed=42
    )

    order1 = collect_order(loader1)

    np.random.random(1000)

    order2 = collect_order(loader2)

    check(
        order1 == order2,
        "Isolation from NumPy global RNG"
    )

    # ==================================================
    # 10. Independent iterator execution states
    # ==================================================

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False
    )

    g1 = iter(loader)
    g2 = iter(loader)

    check(g1 is not g2, "Distinct generator objects")

    X1, Y1 = next(g1)
    X2, Y2 = next(g1)
    X3, Y3 = next(g2)

    check(
        np.array_equal(X1, X3)
        and np.array_equal(Y1, Y3),
        "Independent iterator starting positions"
    )

    check(
        np.array_equal(X2[:, 0], [4, 5, 6, 7]),
        "First iterator state progression"
    )

    X4, Y4 = next(g1)

    check(
        np.array_equal(X4[:, 0], [8, 9]),
        "First iterator final batch"
    )

    expect_error(
        lambda: next(g1),
        StopIteration,
        "Iterator exhaustion"
    )

    X5, Y5 = next(g2)

    check(
        np.array_equal(X5, X2),
        "Second iterator unaffected by exhaustion"
    )

    check(
        collect_order(loader) == list(range(10)),
        "Fresh iteration after exhaustion"
    )

    # ==================================================
    # 11. Lazy evaluation
    # ==================================================

    class CountingDataset:

        def __init__(self, dataset):
            self.dataset = dataset
            self.calls = 0

        def __len__(self):
            return len(self.dataset)

        def __getitem__(self, idx):
            self.calls += 1
            return self.dataset[idx]

    counting_dataset = CountingDataset(dataset)

    loader = DataLoader(
        counting_dataset,
        batch_size=4,
        shuffle=False
    )

    g = iter(loader)

    check(
        counting_dataset.calls == 0,
        "No sample access before next()"
    )

    next(g)

    check(
        counting_dataset.calls == 4,
        "Lazy first batch construction"
    )

    next(g)

    check(
        counting_dataset.calls == 8,
        "Lazy second batch construction"
    )

    next(g)

    check(
        counting_dataset.calls == 10,
        "Lazy final batch construction"
    )

    expect_error(
        lambda: next(g),
        StopIteration,
        "Lazy iterator exhaustion"
    )

    # ==================================================
    # 12. Batch memory isolation
    # ==================================================

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False
    )

    original = dataset.token_ids.copy()

    X, Y = next(iter(loader))

    check(
        not np.shares_memory(X, dataset.token_ids),
        "Input batch memory isolation"
    )

    check(
        not np.shares_memory(Y, dataset.token_ids),
        "Target batch memory isolation"
    )

    check(
        not np.shares_memory(X, Y),
        "Input-target memory isolation"
    )

    X[0, 0] = 999
    Y[0, 0] = 888

    check(
        np.array_equal(dataset.token_ids, original),
        "Batch mutation does not affect dataset"
    )

    check(
        collect_order(loader) == list(range(10)),
        "Subsequent iteration unaffected by mutation"
    )

    # ==================================================
    # 13. NumPy scalar compatibility
    # ==================================================

    loader = DataLoader(
        dataset,
        batch_size=np.int64(4),
        shuffle=np.bool_(False),
        drop_last=np.bool_(True)
    )

    check(
        len(loader) == 2
        and collect_order(loader) == list(range(8)),
        "NumPy scalar compatibility"
    )

    # ==================================================
    # 14. Invalid batch sizes
    # ==================================================

    for value in [0, -1]:

        expect_error(
            lambda: DataLoader(dataset, value),
            ValueError,
            f"Reject batch_size={value}"
        )

    for value in [2.5, True, np.bool_(True), "4", None]:

        expect_error(
            lambda: DataLoader(dataset, value),
            TypeError,
            f"Reject batch_size={value!r}"
        )

    # ==================================================
    # 15. Invalid boolean flags
    # ==================================================

    for value in [1, 0, "True", None]:

        expect_error(
            lambda: DataLoader(
                dataset, 4, shuffle=value
            ),
            TypeError,
            f"Reject shuffle={value!r}"
        )

        expect_error(
            lambda: DataLoader(
                dataset, 4, drop_last=value
            ),
            TypeError,
            f"Reject drop_last={value!r}"
        )

    # ==================================================
    # 16. Invalid dataset and seed
    # ==================================================

    for value in [None, 42, object()]:

        expect_error(
            lambda: DataLoader(value, 4),
            TypeError,
            f"Reject invalid dataset: {type(value).__name__}"
        )

    expect_error(
        lambda: DataLoader(dataset, 4, seed=-1),
        ValueError,
        "Reject negative seed"
    )

    print("=" * 60)
    print("ALL DATALOADER TESTS PASSED")
    print("=" * 60)