import math

import numpy as np
import pytest

from shm.data.piece import Piece, make_bars
from shm.eval import (METRICS, average_metrics, clash_share, groove_consistency, is_valid, n_parts, notes_per_bar,
                      pitch_class_entropy, scale_consistency)


def make_piece(pitches):
    """Quarter notes, one after another."""
    start = np.arange(len(pitches)) * 480
    return Piece(part=start * 0, start=start, duration=start * 0 + 480, pitch=np.array(pitches, dtype=int),
                 bars=make_bars(len(pitches) * 480))


def test_pitch_class_entropy():
    assert pitch_class_entropy(make_piece([60, 72, 48])) == 0                 # only C
    assert pitch_class_entropy(make_piece([60, 62])) == pytest.approx(1)      # two names, equally often
    assert pitch_class_entropy(make_piece(range(60, 72))) == pytest.approx(math.log2(12))


def test_is_valid():
    assert is_valid(make_piece([60, 62, 64, 65, 67]))
    assert not is_valid(make_piece([]))


def test_average_skips_empty_pieces():
    assert average_metrics([make_piece([60]), make_piece([60, 62]), make_piece([])])["pitch class entropy"] == 0.5
    nothing = average_metrics([make_piece([])])
    assert nothing.keys() == METRICS.keys() and all(map(math.isnan, nothing.values()))


def test_counts():
    piece = make_piece([60] * 8)
    piece.part[:2] = 3
    assert notes_per_bar(piece) == 4 and n_parts(piece) == 2


def test_scale_consistency():
    assert scale_consistency(make_piece([62, 64, 66, 67, 69, 71, 73])) == 1      # D major
    assert scale_consistency(make_piece([62, 64, 66, 67, 69, 71, 73, 65])) == 7 / 8
    assert scale_consistency(make_piece(range(60, 72))) == pytest.approx(7 / 12)


def test_groove_consistency():
    piece = make_piece([60] * 8)                                              # two bars with the same rhythm
    assert groove_consistency(piece) == 1
    piece.start[5] += 120                                                     # one note a 16th later: 2 slots differ
    assert groove_consistency(piece) == 1 - 2 / 16
    assert math.isnan(groove_consistency(make_piece([60])))                   # only one bar


def test_clash_share():
    piece = make_piece([60, 60, 60, 61, 73, 67])
    piece.start[:] = [0, 480, 960, 0, 480, 960]                               # C against C#, high C# and G
    assert math.isnan(clash_share(piece))                                     # all in one part
    piece.part[3:] = 1
    assert clash_share(piece) == pytest.approx(2 / 3)
    piece.start[3:] += 1440                                                   # one after the other, never together
    assert math.isnan(clash_share(piece))
