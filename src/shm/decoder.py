from fractions import Fraction
from pathlib import Path

import numpy as np
from music21 import meter, note, stream

from shm.data.piece import TICKS_PER_BEAT, Piece


def write_musicxml(piece: Piece, path: str | Path) -> None:
    """Piece -> MusicXML file (that you can open in MuseScore). All bars must be full."""
    score = stream.Score()
    for number in np.unique(piece.part):
        part = stream.Part()
        previous = None
        for tick, *signature in piece.bars.tolist():
            if signature != previous:
                part.insert(Fraction(tick, TICKS_PER_BEAT), meter.TimeSignature("{}/{}".format(*signature)))
            previous = signature
        mine = piece.part == number
        for start, duration, pitch in zip(piece.start[mine].tolist(), piece.duration[mine].tolist(),
                                          piece.pitch[mine].tolist()):
            part.insert(Fraction(start, TICKS_PER_BEAT),
                        note.Note(pitch, quarterLength=Fraction(duration, TICKS_PER_BEAT)))
        score.insert(0, part)
    score.write("musicxml", fp=str(path))
