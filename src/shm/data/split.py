import hashlib
from collections.abc import Iterator
from pathlib import PurePath
from typing import Literal

from shm.data.piece import Piece
from shm.data.piece_store import PieceStore

Split = Literal["train", "validation", "test"]


def split_of(source: str) -> Split:
    """Which split a file belongs to: 90% train, 5% validation, 5% test.

    It only depends on the file name, so a piece never moves when we add data or change other settings.
    The folder and the extension do not count: mxl/1/Qm.mxl and mid/1/Qm.mid are the same music.
    """
    number = int(hashlib.md5(PurePath(source).stem.encode()).hexdigest(), 16) % 100
    if number < 90:
        return "train"
    return "validation" if number < 95 else "test"


def split_pieces(store: PieceStore, split: Split) -> Iterator[Piece]:
    """The pieces of one split. Split before cutting, so that segments of one piece never end up in two splits."""
    return (store[i] for i, source in enumerate(store.sources) if split_of(source) == split)
