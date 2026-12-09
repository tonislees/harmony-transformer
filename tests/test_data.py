from music21 import corpus
from shm.data import load_notes
from shm.decoder import write_musicxml


def test_bach_chorale_round_trip(tmp_path):
    """A real 4/4 chorale: score -> notes -> MusicXML -> notes gives the same notes."""
    notes = load_notes(corpus.getWork("bwv10.7"))
    assert notes and all(len(n) == 5 for n in notes)
    assert min(n[1] for n in notes) == 0 and all(0 <= n[2] < 16 for n in notes)
    out = tmp_path / "x.musicxml"
    write_musicxml(notes, out)
    assert load_notes(out) == notes
