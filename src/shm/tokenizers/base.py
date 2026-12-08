from abc import ABC, abstractmethod
from pathlib import Path
from typing import Self

import numpy as np

from shm.data.piece import Piece


class SymMusicTokenizer(ABC):
    """Interface for all tokenizers: turns a Piece into rows of integers and back.

    Rows have shape (time, n_fields), and each field has its own vocabulary. A row can be a whole
    note (several fields, e.g., NoteRowTokenizer) or a single token (1 field, e.g., REMI).
    """

    name: str   # short id, e.g. "note_row"; set it in each subclass

    @property
    @abstractmethod
    def vocab_sizes(self) -> list[int]:
        """How many ids each field has, special ids included. The model builds its tables from this."""

    @property
    @abstractmethod
    def bos_row(self) -> list[int]:
        """The row that starts every piece."""

    @property
    @abstractmethod
    def eos_row(self) -> list[int]:
        """The row that ends every piece. Its first id must mean "end" and nothing else (see is_end)."""

    @property
    @abstractmethod
    def pad_row(self) -> list[int]:
        """The row used to fill up short pieces in a batch."""

    @abstractmethod
    def piece_to_rows(self, piece: Piece) -> np.ndarray:
        """Used by encode. Returns only the music rows, no BOS or EOS. Every bar of the piece is full and supported."""

    @abstractmethod
    def rows_to_piece(self, rows: np.ndarray) -> Piece:
        """Used by decode. Gets only music rows, maybe none, and they can be nonsense from a model.

        Notes must come back sorted by start, then part, then pitch.
        """

    @abstractmethod
    def save(self, path: Path) -> None:
        """Write everything needed to rebuild this tokenizer (settings, learned vocabulary) to one .json file."""

    @classmethod
    @abstractmethod
    def load(cls, path: Path) -> Self:
        """Rebuild a tokenizer written by save."""

    @property
    def time_signatures(self) -> list[tuple[int, int]]:
        """Which time signatures encode accepts. Override it to support more than 4/4."""
        return [(4, 4)]

    @property
    def n_fields(self) -> int:
        """How many integers one row has."""
        return len(self.vocab_sizes)

    def is_end(self, row) -> bool:
        """Is the piece over? Only looks at the first field, so generation can stop before picking the others."""
        return bool(row[0] == self.eos_row[0])

    def encode(self, piece: Piece) -> np.ndarray:
        """Piece -> ints of shape (time, n_fields): BOS row, music, EOS row. No padding or cutting to SEQ_LEN.

        A pickup becomes a full bar that starts with silence.
        Raises ValueError if the piece has bars or time signatures the tokenizer does not support.
        """
        for numerator, denominator in np.unique(piece.bars[:, 1:], axis=0).tolist():
            if (numerator, denominator) not in self.time_signatures:
                raise ValueError(f"{self.name} does not support {numerator}/{denominator}")
        return np.concatenate([[self.bos_row], self.piece_to_rows(piece.fill_pickup()), [self.eos_row]])

    def decode(self, rows: np.ndarray) -> Piece:
        """Rows -> Piece. Stops at the first EOS, if there is one, and skips rows with a special id in any field."""
        rows = np.asarray(rows, dtype=np.int64).reshape(-1, self.n_fields)
        ends = np.flatnonzero(rows[:, 0] == self.eos_row[0])
        if len(ends):
            rows = rows[:ends[0]]
        special = (rows == self.bos_row) | (rows == self.eos_row) | (rows == self.pad_row)
        return self.rows_to_piece(rows[~special.any(axis=1)])
