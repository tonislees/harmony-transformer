import numpy as np
from music21 import converter
from shm.data.piece import Piece
from shm.decoder import write_musicxml

def test_write_file(tmp_path):
    """Two parts, a bar of 3/4 and a bar of 4/4: the same notes and time signatures come back."""
    out = tmp_path / "x.musicxml"
    write_musicxml(Piece(part=np.array([0, 1, 0]), start=np.array([0, 0, 1440]), duration=np.array([480, 960, 120]),
                         pitch=np.array([60, 48, 62]), bars=np.array([[0, 3, 4], [1440, 4, 4]])), out)
    parts = converter.parse(out, forceSource=True, storePickle=False).parts
    assert [[(n.offset, n.quarterLength, n.pitch.midi) for n in p.flatten().notes] for p in parts] == [
        [(0, 1, 60), (3, 0.25, 62)], [(0, 2, 48)]]
    assert [t.ratioString for t in parts[0].flatten().getElementsByClass("TimeSignature")] == ["3/4", "4/4"]
