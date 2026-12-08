from collections import Counter

import numpy as np
import pytest

from shm.config import MusicConfig
from shm.data.piece import Piece
from shm.data.segments import SegmentConfig, cut_segments, take_bars, transpose_to_c

BAR = 1920


def make_piece(signatures, keys=((0, 0, 0),), parts=1, pickup=0):
    """Each bar starts with four 16th notes. The pitch is the bar number. pickup = how many ticks bar 0 is too short."""
    lengths = [n * BAR // d for n, d in signatures]
    lengths[0] -= pickup
    starts = np.cumsum([0] + lengths[:-1])
    start = np.concatenate([s + np.arange(4) * 120 for s in starts])
    return Piece(part=np.arange(len(start)) % parts, start=start, duration=np.full(len(start), 120),
                 pitch=np.repeat(np.arange(len(starts)), 4),
                 bars=np.column_stack([starts, signatures]), keys=np.array(keys).reshape(-1, 3))


def test_cuts_around_other_time_signatures():
    skipped = Counter()
    segments = cut_segments(make_piece([(4, 4)] * 40 + [(2, 4)] + [(4, 4)] * 20), skipped=skipped)
    assert [len(s.bars) for s in segments] == [16, 16, 8, 16]
    assert [s.pitch[0] for s in segments] == [0, 16, 32, 41]      # the first bar of each
    assert all(s.start[0] == 0 and s.bars[0, 0] == 0 for s in segments)
    assert skipped == {"time signature 2/4": 1, "too few bars": 4}


def test_two_two_and_mixed_signatures():
    assert cut_segments(make_piece([(2, 2)] * 8))[0].bars[:, 1:].tolist() == [[4, 4]] * 8
    mixed = make_piece([(4, 4)] * 4 + [(3, 4)] * 4)
    assert cut_segments(mixed) == []
    segment, = cut_segments(mixed, config=SegmentConfig(time_signatures=((4, 4), (3, 4))))
    assert segment.bars.tolist() == mixed.bars.tolist()


def test_pickup_becomes_a_full_bar():
    segment, = cut_segments(make_piece([(4, 4)] * 8, pickup=1440))
    assert segment.start[0] == 1440
    assert segment.bars[:, 0].tolist() == [i * BAR for i in range(8)]


def test_long_note_is_shortened():
    piece = make_piece([(4, 4)] * 4)
    piece.duration[7] = 5 * BAR                                   # starts in bar 1, at tick 360
    first, second = take_bars(piece, 0, 2), take_bars(piece, 2, 4)
    assert first.start[-1] + first.duration[-1] == 2 * BAR
    assert len(second.pitch) == 8                                 # it does not come back in the next one


def test_keys_follow_the_segment():
    piece = make_piece([(4, 4)] * 6, keys=[(0, 1, 0), (BAR, -3, 1), (3 * BAR, 2, 0), (5 * BAR, 0, 0)])
    assert take_bars(piece, 2, 5).keys.tolist() == [[0, -3, 1], [BAR, 2, 0]]
    assert take_bars(piece, 3, 5).keys.tolist() == [[0, 2, 0]]
    assert take_bars(make_piece([(4, 4)] * 2, keys=[]), 0, 1).keys.shape == (0, 3)


def test_skips():
    def reasons(piece, music=MusicConfig(), **settings):
        skipped = Counter()
        assert cut_segments(piece, music, SegmentConfig(**settings), skipped) == []
        return skipped

    piece = make_piece([(4, 4)] * 8, parts=5)
    five_parts = MusicConfig(max_parts=5)
    assert reasons(piece) == {"too many parts": 8}
    assert reasons(piece, five_parts, min_notes=33) == {"too few notes": 8}
    piece.start[[1, 5]] += 40                                     # 2 of 32 notes = 6%
    assert reasons(piece, five_parts) == {"off the grid": 8}
    assert len(cut_segments(piece, five_parts, SegmentConfig(max_off_grid=0.1))) == 1


@pytest.mark.parametrize("sharps, tonic", [(0, 60), (1, 67), (2, 62), (-1, 65), (-3, 63), (6, 66), (-6, 66), (7, 61)])
def test_transpose_to_c(sharps, tonic):
    piece = make_piece([(4, 4)], keys=[(0, sharps, 0), (960, sharps + 1, 0)])
    piece.pitch[:] = tonic
    moved = transpose_to_c(piece)
    assert (moved.pitch % 12 == 0).all() and (abs(moved.pitch - tonic) <= 6).all()
    assert moved.keys[:, 1].tolist() == [0, 1]


def test_transpose_stays_in_midi_range():
    for sharps, pitch in [(2, 1), (-1, 2), (1, 127), (-2, 126)]:
        piece = make_piece([(4, 4)], keys=[(0, sharps, 0)])
        piece.pitch[:] = pitch
        assert 0 <= transpose_to_c(piece).pitch[0] <= 127
