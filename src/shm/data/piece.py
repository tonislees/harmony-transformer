"""The shared music format: what loaders make, and what tokenizers read and write.

Nothing here depends on music21, symusic, or MidiTok, so any file type and any tokenizer can meet in the middle.
"""
from dataclasses import dataclass, field, replace
import numpy as np

TICKS_PER_BEAT = 480   # one beat (quarter note) = 480 ticks. Exact for 16ths (120), triplets (160) and quintuplets (96)


def ticks_per_bar(numerator, denominator):
    """Length of a full bar: 4/4 -> 1920, 3/4 -> 1440, 6/8 -> 1440."""
    return numerator * 4 * TICKS_PER_BEAT // denominator


def make_bars(end, time_signatures=((0, 4, 4),)):
    """Build Piece.bars when only the time signatures are known (MIDI): full bars until tick `end`, at least one.

    time_signatures: list of (start tick, numerator, denominator), sorted, the first one at tick 0.
    """
    bars = []
    for i, (tick, numerator, denominator) in enumerate(time_signatures):
        stop = time_signatures[i + 1][0] if i + 1 < len(time_signatures) else end
        while tick < min(stop, end) or not bars:
            bars.append((tick, numerator, denominator))
            tick += ticks_per_bar(numerator, denominator)
    return np.array(bars, dtype=np.int64)


@dataclass
class Piece:
    """One piece of music: its notes and bars, and if known its keys and instruments.

    Notes are stored as columns: note i is part[i], start[i], duration[i], pitch[i].
    Times are exact ticks, not rounded to a grid: each tokenizer picks its own grid.
    The first bar starts at tick 0. It can be shorter than its time signature says (a pickup).

    Example, a one-beat pickup on middle C, then an E that fills a 4/4 bar:
        Piece(part=np.array([0, 0]), start=np.array([0, 480]),
              duration=np.array([480, 1920]), pitch=np.array([60, 64]),
              bars=np.array([[0, 4, 4], [480, 4, 4]]))
    """
    part: np.ndarray       # which instrument (0 = first, 1 = second, ...)
    start: np.ndarray      # when the note starts, in ticks from the start of the piece
    duration: np.ndarray   # how long it lasts, in ticks
    pitch: np.ndarray      # how high it is, as a MIDI number 0..127 (60 = middle C)
    bars: np.ndarray       # one row per bar (at least one): start tick, numerator, denominator
    # one row per key change: start tick, sharps (-3 = three flats), mode (0 major, 1 minor, -1 unknown). Can be empty
    keys: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.int64))
    # one MIDI program per part (0 = piano, 40 = violin, -1 = unknown). Can be empty
    instruments: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))

    def fill_pickup(self) -> "Piece":
        """The same music with the pickup made a full bar by adding silence in front of it.

        After this every bar has its full length, which tokenizers need.
        Raises ValueError if a later bar is too short or too long. The last bar is not checked.
        """
        starts = self.bars[:, 0]
        missing = ticks_per_bar(self.bars[:-1, 1], self.bars[:-1, 2]) - np.diff(starts)
        if (missing[:1] < 0).any() or missing[1:].any():
            raise ValueError("a bar does not have the length its time signature says")
        if not missing.any():
            return self
        bars = self.bars.copy()
        bars[1:, 0] += missing[0]
        keys = self.keys.copy()
        keys[keys[:, 0] > 0, 0] += missing[0]      # a key from the very start stays at the start
        return replace(self, start=self.start + missing[0], bars=bars, keys=keys)
