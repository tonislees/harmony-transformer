import signal
import time
from dataclasses import fields
import numpy as np
import pytest
from shm.config import DATA_DIR
from shm.data.loaders.base import PieceLoader, clean_notes, merge_split_bars
from shm.data.loaders.pdmx import PdmxLoader
from shm.data.piece import Piece
from shm.data.piece_store import PieceStore, write_pieces

# clarinet in Bb (sounds 2 semitones lower): chord symbol, grace note, C tied over the barline, and an E on top of its
# second half. The second part is drums, the third is a bass.
XML = """<?xml version="1.0"?><score-partwise version="3.1"><part-list>
<score-part id="P1"><part-name>Clarinet</part-name></score-part>
<score-part id="P2"><part-name>Drums</part-name></score-part>
<score-part id="P3"><part-name>Xyz</part-name><score-instrument id="I"><instrument-name>B</instrument-name>
</score-instrument><midi-instrument id="I"><midi-program>33</midi-program></midi-instrument></score-part></part-list>
<part id="P1">
<measure number="1"><attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time>
<key><fifths>2</fifths><mode>major</mode></key><transpose><diatonic>-1</diatonic><chromatic>-2</chromatic></transpose></attributes>
<harmony><root><root-step>C</root-step></root><kind>major</kind></harmony>
<note><grace/><pitch><step>D</step><octave>4</octave></pitch><type>eighth</type></note>
<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><tie type="start"/></note></measure>
<measure number="2"><attributes><key><fifths>-1</fifths></key></attributes>
<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><tie type="stop"/></note>
<note><chord/><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration></note></measure></part>
<part id="P2">
<measure number="1"><attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time>
<clef><sign>percussion</sign></clef></attributes>
<note><pitch><step>D</step><octave>2</octave></pitch><duration>4</duration></note></measure>
<measure number="2"><note><rest/><duration>4</duration></note></measure></part>
<part id="P3">
<measure number="1"><attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
<note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration></note></measure>
<measure number="2"><note><rest/><duration>4</duration></note></measure></part>
</score-partwise>"""


def piece(notes, bars):
    """notes: list of (part, start, duration, pitch) in ticks"""
    return Piece(*np.array(notes, dtype=int).reshape(-1, 4).T, bars=np.array(bars))


def as_list(p):
    return list(zip(p.part.tolist(), p.start.tolist(), p.duration.tolist(), p.pitch.tolist()))


def test_pdmx_reads_musicxml(tmp_path):
    path = tmp_path / "x.musicxml"
    path.write_text(XML)
    loader = PdmxLoader()
    loader.min_notes = 1
    p = loader.load(path)
    assert as_list(p) == [(0, 0, 3840, 58), (1, 0, 1920, 48), (0, 1920, 1920, 62)]
    assert p.bars.tolist() == [[0, 4, 4], [1920, 4, 4]]
    assert p.keys.tolist() == [[0, 0, 0], [1920, -3, -1]]   # written D major and one flat, sounds 2 semitones lower
    assert p.instruments.tolist() == [71, 32]               # clarinet (from the name) and bass (from the MIDI program)


def ending(number, last=True):
    """MusicXML for a one-bar ending: (left barline, right barline). last=False ends with a repeat sign."""
    if number is None:
        return "", ""
    repeat = "" if last else '<repeat direction="backward"/>'
    return (f'<barline location="left"><ending number="{number}" type="start"/></barline>',
            f'<barline location="right"><ending number="{number}" type="stop"/>{repeat}</barline>')


@pytest.mark.parametrize("endings, expected", [
    ([ending(None), ending(1, last=False), ending(2)], "CE"),                          # written C, 1. D, 2. E
    ([ending(None), ending(1, last=False), ending(None)], "CE"),                       # the "2." bracket is missing
    ([ending(None), ending(1, last=False), ending(2, last=False), ending(3)], "CF"),   # three endings
    ([ending(None), ending(None), ending(1, last=False)], "CDE"),                      # nothing comes after the "1."
])
def test_pdmx_keeps_only_the_last_ending(tmp_path, endings, expected):
    measures = ""
    for i, (left, right) in enumerate(endings):
        # one whole note per bar: C, D, E, F
        measures += (f'<measure number="{i + 1}">{left}<attributes><divisions>1</divisions><time><beats>4</beats>'
                     f'<beat-type>4</beat-type></time></attributes><note><pitch><step>{"CDEF"[i]}</step>'
                     f'<octave>4</octave></pitch><duration>4</duration></note>{right}</measure>')
    path = tmp_path / "x.musicxml"
    path.write_text('<?xml version="1.0"?><score-partwise version="3.1"><part-list><score-part id="P1"><part-name>'
                    f'P</part-name></score-part></part-list><part id="P1">{measures}</part></score-partwise>')
    loader = PdmxLoader()
    loader.min_notes = 1
    p = loader.load(path)
    assert p.pitch.tolist() == [{"C": 60, "D": 62, "E": 64, "F": 65}[c] for c in expected]
    assert p.start.tolist() == p.bars[:, 0].tolist() == [1920 * i for i in range(len(expected))]


def test_pdmx_tie_into_second_ending(tmp_path):
    """C is tied into both endings. After dropping the first one it must still be one long note."""
    def measure(i, tie, barlines):
        return (f'<measure number="{i}">{barlines[0]}<attributes><divisions>1</divisions><time><beats>4</beats>'
                f'<beat-type>4</beat-type></time></attributes><note><pitch><step>C</step><octave>4</octave></pitch>'
                f'<duration>4</duration><tie type="{tie}"/></note>{barlines[1]}</measure>')
    path = tmp_path / "x.musicxml"
    path.write_text('<?xml version="1.0"?><score-partwise version="3.1"><part-list><score-part id="P1"><part-name>'
                    'P</part-name></score-part></part-list><part id="P1">' + measure(1, "start", ending(None))
                    + measure(2, "stop", ending(1, last=False)) + measure(3, "stop", ending(2))
                    + '</part></score-partwise>')
    loader = PdmxLoader()
    loader.min_notes = 1
    assert as_list(loader.load(path)) == [(0, 0, 3840, 60)]


def test_clean_notes():
    p = piece([(1, 0, 480, 60), (0, 480, 480, 60), (0, 0, 0, 72), (0, 0, 240, 60), (0, 0, 480, 60)], [[0, 4, 4]])
    assert as_list(clean_notes(p)) == [(0, 0, 480, 60), (1, 0, 480, 60), (0, 480, 480, 60)]
    assert as_list(clean_notes(piece([], [[0, 4, 4]]))) == []


@pytest.mark.parametrize("starts, end, expected", [
    ([0, 1920, 3360, 3840], 5760, [0, 1920, 3840]),        # 3 + 1 beats in the middle
    ([0, 1920, 3360], 3840, [0, 1920]),                    # 3 + 1 beats at the end
    ([0, 480, 1440, 1920], 3840, [0, 1920]),               # 1 + 2 + 1 beats
    ([0, 480, 2400], 4320, [0, 480, 2400]),                # a pickup is not a split bar
    ([0, 1920, 3360, 5280], 7200, [0, 1920, 3360, 5280]),  # 3 beats, then full bars: cannot be fixed
])
def test_merge_split_bars(starts, end, expected):
    p = merge_split_bars(piece([(0, 0, end, 60)], [[s, 4, 4] for s in starts]))
    assert p.bars[:, 0].tolist() == expected


class FakeLoader(PieceLoader):
    name = "fake"
    min_notes = 1
    files = ["good", "empty", "bad bar", "broken", "good 2"]

    def paths(self):
        return [DATA_DIR / name for name in self.files]

    def read(self, path):
        if path.name == "broken":
            raise KeyError("oops")
        if path.name == "slow":
            time.sleep(30)
        bars = [[0, 4, 4], [1920, 4, 4], [2400, 4, 4]] if path.name == "bad bar" else [[0, 4, 4], [480, 4, 4]]
        notes = {"empty": [], "good 2": [(0, 0, 480, 72), (1, 480, 1920, 50)]}
        p = piece(notes.get(path.name, [(0, 0, 4320, 60)]), bars)
        if path.name == "good 2":
            p.keys, p.instruments = np.array([[0, -3, 1], [480, 2, -1]]), np.array([40, -1])
        return p


SKIPPED = {"too few notes": 1, "a bar does not have the length its time signature says": 1, "cannot read: KeyError": 1}


def test_skipped_files_are_counted():
    loader = FakeLoader()
    assert [path.name for path, _ in loader.pieces()] == ["good", "good 2"]
    assert loader.skipped == SKIPPED


def test_workers_give_the_same_result():
    one, two = FakeLoader(), FakeLoader()
    one.files = two.files = FakeLoader.files * 5           # more than one chunk of 8
    for (path1, piece1), (path2, piece2) in zip(one.pieces(), two.pieces(workers=2), strict=True):
        assert path1 == path2 and as_list(piece1) == as_list(piece2)
    assert one.skipped == two.skipped


@pytest.mark.skipif(not hasattr(signal, "SIGALRM"), reason="no time limit on Windows")
@pytest.mark.parametrize("workers", [1, 2])
def test_slow_files_are_skipped(workers):
    loader = FakeLoader()
    loader.files, loader.max_seconds = ["slow", "good"], 0.2
    assert [path.name for path, _ in loader.pieces(workers=workers)] == ["good"]
    assert loader.skipped == {"took longer than 0.2 seconds": 1}


def test_fill_pickup_moves_keys():
    p = FakeLoader().load(DATA_DIR / "good 2").fill_pickup()   # one-beat pickup, so everything moves 3 beats
    assert p.start.tolist() == [1440, 1920] and p.keys.tolist() == [[0, -3, 1], [1920, 2, -1]]


def test_save_and_open_again(tmp_path):
    loader = FakeLoader()
    loader.save(tmp_path / "pieces")
    store = PieceStore(tmp_path / "pieces")
    assert store.sources == ["good", "good 2"] and store.skipped == SKIPPED
    originals = [p for _, p in loader.pieces()]
    for field in fields(Piece):                        # every field, so a new one cannot be forgotten in PieceStore
        assert len(getattr(originals[1], field.name)), f"give {field.name} a value in FakeLoader, or this tests nothing"
        for saved, original in zip(store, originals, strict=True):
            assert getattr(saved, field.name).tolist() == getattr(original, field.name).tolist(), field.name
    assert as_list(store[-1]) == as_list(store[1])
    with pytest.raises(FileExistsError):               # never overwrite hours of work by accident
        loader.save(tmp_path / "pieces")


def test_stopped_run_does_not_look_finished(tmp_path):
    def stopped():
        yield "a", piece([(0, 0, 480, 60)], [[0, 4, 4]])
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        write_pieces(tmp_path / "pieces", stopped(), {})
    assert not (tmp_path / "pieces").exists()
    FakeLoader().save(tmp_path / "pieces")             # and we can just start again


def test_pdmx_paths_without_csv(tmp_path, monkeypatch):
    """The subset list is enough, and scores that are not on disk are left out."""
    monkeypatch.setattr("shm.data.loaders.pdmx.DATA_DIR", tmp_path)
    for name in ("subset_paths/rated.txt", "mxl/1/11/a.mxl"):
        (tmp_path / name).parent.mkdir(parents=True)
        (tmp_path / name).write_text("./data/1/11/a.json\n./data/1/11/b.json\n")
    assert PdmxLoader("rated").paths() == [tmp_path / "mxl/1/11/a.mxl"]
