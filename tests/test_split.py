from collections import Counter

import numpy as np

from shm.data.piece import Piece, make_bars
from shm.data.piece_store import PieceStore, write_pieces
from shm.data.split import split_of, split_pieces


def test_split_sizes():
    counts = Counter(split_of(f"mxl/{i}.mxl") for i in range(10000))
    assert abs(counts["train"] - 9000) < 150
    assert abs(counts["validation"] - 500) < 100 and abs(counts["test"] - 500) < 100


def test_split_never_changes():
    """If this fails, pieces that old models were trained on can now be in the test split."""
    expected = {"0.mxl": "train", "1.mxl": "train", "5.mxl": "validation", "16.mxl": "test", "18.mxl": "test", "20.mxl": "test"}
    assert {name: split_of(name) for name in expected} == expected
    assert split_of("mxl/1/11/Qm.mxl") == split_of("/other/place/Qm.mid")


def test_every_piece_is_in_one_split(tmp_path):
    def piece(pitch):
        return Piece(np.array([0]), np.array([0]), np.array([480]), np.array([pitch]), make_bars(480))

    write_pieces(tmp_path / "store", ((f"{i}.mxl", piece(i)) for i in range(100)), {})
    store = PieceStore(tmp_path / "store")
    splits = {name: [p.pitch[0] for p in split_pieces(store, name)] for name in ("train", "validation", "test")}
    assert all(splits.values())
    assert sorted(sum(splits.values(), [])) == list(range(100))
