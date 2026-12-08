from collections import Counter
from dataclasses import dataclass, replace

import numpy as np

from shm.config import MusicConfig
from shm.data.piece import TICKS_PER_BEAT, Piece, ticks_per_bar


@dataclass(frozen=True)
class SegmentConfig:
    """Which segments are good enough to train on. How big they can get is in MusicConfig."""
    min_bars: int = 8            # drop leftovers shorter than this
    min_notes: int = 16          # drop segments with fewer notes
    max_off_grid: float = 0.05   # drop segments where a larger share of the notes starts off the grid (triplets)
    time_signatures: tuple[tuple[int, int], ...] = ((4, 4),)   # cut around bars with any other. 2/2 counts as 4/4
    to_c: bool = True            # move every segment to C major / A minor (see transpose_to_c)

    def __post_init__(self):     # .toml and .json files have lists, not tuples
        object.__setattr__(self, "time_signatures", tuple((n, d) for n, d in self.time_signatures))


def cut_segments(piece: Piece, music: MusicConfig = MusicConfig(), config: SegmentConfig = SegmentConfig(),
                 skipped: Counter | None = None) -> list[Piece]:
    """Cut a piece into short pieces that each start at tick 0, and drop the ones we do not want to train on.

    Example with 4/4 only: 40 bars of 4/4, one bar of 2/4, 20 bars of 4/4 -> segments of 16, 16, 8, and 16 bars.
    skipped: counts how many bars were dropped and why, {reason: bars}.
    """
    skipped = Counter() if skipped is None else skipped
    piece = two_two_to_four_four(piece.fill_pickup())
    n_parts = piece.part.max(initial=-1) + 1

    segments = []
    for first, last in find_stretches(piece.bars, config.time_signatures, skipped):
        for begin in range(first, last, music.max_bars):
            segment = take_bars(piece, begin, min(begin + music.max_bars, last))
            reason = why_skip(segment, n_parts, music, config)
            if reason:
                skipped[reason] += len(segment.bars)
            else:
                segments.append(transpose_to_c(segment) if config.to_c else segment)
    return segments


def two_two_to_four_four(piece: Piece) -> Piece:
    """Call 2/2 bars 4/4. They are equally long, so the notes stay the same."""
    bars = piece.bars.copy()
    bars[(bars[:, 1:] == 2).all(axis=1), 1:] = 4
    return replace(piece, bars=bars)


def find_stretches(bars: np.ndarray, allowed: tuple[tuple[int, int], ...], skipped: Counter) -> list[tuple[int, int]]:
    """Where the unbroken runs of allowed time signatures are, as (first bar, last bar + 1)."""
    stretches = []
    first = 0
    for i, (_, numerator, denominator) in enumerate(bars.tolist()):
        if (numerator, denominator) not in allowed:
            skipped[f"time signature {numerator}/{denominator}"] += 1
            if first < i:
                stretches.append((first, i))
            first = i + 1
    if first < len(bars):
        stretches.append((first, len(bars)))
    return stretches


def take_bars(piece: Piece, first: int, last: int) -> Piece:
    """Bars first..last-1 as a new piece that starts at tick 0. All bars must be full.

    A note belongs to the segment it starts in and is shortened if it runs past the end.
    """
    bars = piece.bars[first:last].copy()
    begin, end = bars[0, 0], bars[-1, 0] + ticks_per_bar(*bars[-1, 1:])
    bars[:, 0] -= begin

    inside = (piece.start >= begin) & (piece.start < end)
    start = piece.start[inside]
    duration = np.minimum(piece.duration[inside], end - start)

    current = max(np.searchsorted(piece.keys[:, 0], begin, side="right") - 1, 0)   # the key we are in at `begin`
    keys = piece.keys[current:]
    keys = keys[keys[:, 0] < end].copy()
    keys[:, 0] = np.maximum(keys[:, 0] - begin, 0)
    return replace(piece, part=piece.part[inside], start=start - begin, duration=duration,
                   pitch=piece.pitch[inside], bars=bars, keys=keys)


def why_skip(segment: Piece, n_parts: int, music: MusicConfig, config: SegmentConfig) -> str | None:
    """The reason to drop this segment, or None to keep it. n_parts: how many parts the whole piece has."""
    if n_parts > music.max_parts:
        return "too many parts"
    if len(segment.bars) < config.min_bars:
        return "too few bars"
    if len(segment.pitch) < max(config.min_notes, 1):
        return "too few notes"
    off_grid = segment.start % (TICKS_PER_BEAT // music.slots_per_beat) != 0
    if off_grid.mean() > config.max_off_grid:
        return "off the grid"
    return None


def transpose_to_c(piece: Piece) -> Piece:
    """Move the music so that it starts with no sharps or flats (C major or A minor), by at most 6 semitones.

    Later key changes move along. A piece without a known key stays as it is.
    """
    if not len(piece.keys) or not len(piece.pitch):
        return piece
    sharps = piece.keys[0, 1]
    shift = (6 - 7 * sharps) % 12 - 6          # one more sharp = 7 semitones up, so go back 7 for each
    if piece.pitch.min() + shift < 0:          # would leave the MIDI range: use the C an octave away
        shift += 12
    elif piece.pitch.max() + shift > 127:
        shift -= 12
    keys = piece.keys.copy()
    keys[:, 1] = (keys[:, 1] - sharps + 5) % 12 - 5   # keep it between 5 flats and 6 sharps
    return replace(piece, pitch=piece.pitch + shift, keys=keys)
