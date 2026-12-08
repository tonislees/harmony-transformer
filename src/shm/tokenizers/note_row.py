from pathlib import Path
from typing import Self

import numpy as np

from shm.config import Config
from shm.data.piece import TICKS_PER_BEAT, Piece, make_bars
from shm.tokenizers.base import SymMusicTokenizer


def to_slots(ticks, slots_per_beat):
    """Ticks -> the nearest slot (exactly halfway goes up)."""
    return (np.asarray(ticks, dtype=np.int64) * slots_per_beat + TICKS_PER_BEAT // 2) // TICKS_PER_BEAT


class NoteRowTokenizer(SymMusicTokenizer):
    """Our own format: one note = one row of 5 integers. Only supports 4/4.

    part  = which instrument
    bar   = which bar the note starts in
    pos   = which slot inside that bar
    pitch = MIDI number
    dur   = length in slots, stored minus 1 (a one-slot note is 0)

    Notes in too late bars or parts are dropped, and too long notes are shortened (see Config).
    Each field has three extra ids after its real values: BOS, EOS and PAD.
    """

    name = "note_row"

    def __init__(self, config: Config = Config()):
        self.config = config
        self.slots_per_bar = 4 * config.slots_per_beat
        # how many real values each field has: part, bar, pos, pitch, dur
        self.sizes = [config.max_parts, config.max_bars, self.slots_per_bar, 128, config.max_dur]

    @property
    def vocab_sizes(self) -> list[int]:
        return [s + 3 for s in self.sizes]

    @property
    def bos_row(self) -> list[int]:
        return list(self.sizes)

    @property
    def eos_row(self) -> list[int]:
        return [s + 1 for s in self.sizes]

    @property
    def pad_row(self) -> list[int]:
        return [s + 2 for s in self.sizes]

    def piece_to_rows(self, piece: Piece) -> np.ndarray:
        c = self.config
        bar, pos = np.divmod(to_slots(piece.start, c.slots_per_beat), self.slots_per_bar)
        dur = np.clip(to_slots(piece.duration, c.slots_per_beat), 1, c.max_dur) - 1
        notes = np.stack([bar, pos, piece.part, piece.pitch, dur], axis=1).astype(np.int64)
        notes = notes[(notes[:, 0] < c.max_bars) & (notes[:, 2] < c.max_parts)]
        notes = np.unique(notes, axis=0)          # sorts by bar, pos, part, pitch, dur and drops exact copies
        return notes[:, [2, 0, 1, 3, 4]]          # -> part, bar, pos, pitch, dur

    def rows_to_piece(self, rows: np.ndarray) -> Piece:
        part, bar, pos, pitch, dur = rows.T
        ticks_per_slot = TICKS_PER_BEAT // self.config.slots_per_beat
        start = (bar * self.slots_per_bar + pos) * ticks_per_slot
        order = np.lexsort((pitch, part, start))  # last key counts most: start, then part, then pitch
        duration = (dur + 1) * ticks_per_slot
        return Piece(part=part[order], start=start[order], duration=duration[order], pitch=pitch[order],
                     bars=make_bars(end=(start + duration).max(initial=0)))

    def save(self, path: Path) -> None:
        self.config.save(path)

    @classmethod
    def load(cls, path: Path) -> Self:
        return cls(Config.load(path))
