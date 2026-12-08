import json
from dataclasses import asdict
from pathlib import Path
from typing import Self

import numpy as np

from shm.config import MusicConfig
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

    Notes in too late bars or parts are dropped, and too long notes are shortened (see MusicConfig).
    Each field has three extra ids after its real values: BOS, EOS and PAD.
    """

    name = "note_row"

    def __init__(self, music: MusicConfig = MusicConfig()):
        self.music = music
        self.slots_per_bar = 4 * music.slots_per_beat
        # how many real values each field has: part, bar, pos, pitch, dur
        self.sizes = [music.max_parts, music.max_bars, self.slots_per_bar, 128, music.max_dur]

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
        m = self.music
        bar, pos = np.divmod(to_slots(piece.start, m.slots_per_beat), self.slots_per_bar)
        dur = np.clip(to_slots(piece.duration, m.slots_per_beat), 1, m.max_dur) - 1
        notes = np.stack([bar, pos, piece.part, piece.pitch, dur], axis=1).astype(np.int64)
        notes = notes[(notes[:, 0] < m.max_bars) & (notes[:, 2] < m.max_parts)]
        notes = np.unique(notes, axis=0)          # sorts by bar, pos, part, pitch, dur and drops exact copies
        return notes[:, [2, 0, 1, 3, 4]]          # -> part, bar, pos, pitch, dur

    def rows_to_piece(self, rows: np.ndarray) -> Piece:
        part, bar, pos, pitch, dur = rows.T
        ticks_per_slot = TICKS_PER_BEAT // self.music.slots_per_beat
        start = (bar * self.slots_per_bar + pos) * ticks_per_slot
        order = np.lexsort((pitch, part, start))  # last key counts most: start, then part, then pitch
        duration = (dur + 1) * ticks_per_slot
        return Piece(part=part[order], start=start[order], duration=duration[order], pitch=pitch[order],
                     bars=make_bars(end=(start + duration).max(initial=0)))

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self.music), indent=2))

    @classmethod
    def load(cls, path: Path) -> Self:
        return cls(MusicConfig(**json.loads(Path(path).read_text())))
