import numpy as np

from Data.DataLoader import DataLoader
from Data.Sequence_Dataset import Sequence_Dataset

from functools import partial
from Data.Collate import pad_collate


def test_sequence_dataset():
    sequences = [np.arange(129), np.arange(130), [200, 201]]
    dataset = Sequence_Dataset(sequences)

    assert dataset._samples == [
        (0, 0, 128), (1, 0, 128), (1, 128, 129), (2, 0, 1)
    ]

    for i, (index, start, end) in enumerate(dataset._samples):
        x, y = dataset[i]
        assert np.shares_memory(x, dataset.sequences[index])
        assert np.shares_memory(y, dataset.sequences[index])
        assert np.array_equal(x, sequences[index][start:end])
        assert np.array_equal(y, sequences[index][start + 1:end + 1])

    loader = DataLoader(
        dataset,
        batch_size=3,
        shuffle=False,
        collate_fn=partial(pad_collate, pad_id=202),
    )
    (X, Y), (last_x, last_y) = list(loader)
    assert X.shape == Y.shape == (3, 128)
    assert X[2, 0] == 128 and Y[2, 0] == 129
    assert np.all(X[2, 1:] == 202) and np.all(Y[2, 1:] == 202)
    assert np.array_equal(last_x, [[200]])
    assert np.array_equal(last_y, [[201]])


if __name__ == "__main__":
    test_sequence_dataset()
    print("ALL SEQUENCE DATASET TESTS PASSED")
