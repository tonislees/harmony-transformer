"""Every tokenizer has to pass the same tests. Add new ones to TOKENIZERS."""
import numpy as np
import pytest
from shm.config import MusicConfig
from shm.data.piece import TICKS_PER_BEAT, Piece, make_bars
from shm.tokenizers.miditok_wrapper import MidiTokTokenizer
from shm.tokenizers.note_row import NoteRowTokenizer

TOKENIZERS = {
    "note_row": NoteRowTokenizer,
    "MMM": lambda: MidiTokTokenizer.create("MMM", base_tokenizer="REMI"),
    "PerTok": lambda: MidiTokTokenizer.create(
        "PerTok", ticks_per_quarter=TICKS_PER_BEAT, use_microtiming=False, max_microtiming_shift=0),
}
for _name in ["REMI", "BEAT", "TSD", "MIDILike", "Structured", "Octuple", "CPWord"]:
    TOKENIZERS[_name] = lambda n=_name: MidiTokTokenizer.create(n)


@pytest.fixture(params=TOKENIZERS)
def tok(request):
    return TOKENIZERS[request.param]()


def make_piece(notes, bars=None):
    """list of (part, start, duration, pitch), times in beats -> Piece. bars = the same as Piece.bars, or None for 4/4"""
    part, start, duration, pitch = np.array(notes, dtype=float).reshape(-1, 4).T
    start, duration = (start * TICKS_PER_BEAT).astype(int), (duration * TICKS_PER_BEAT).astype(int)
    bars = make_bars((start + duration).max(initial=0)) if bars is None else np.array(bars)
    return Piece(part.astype(int), start, duration, pitch.astype(int), bars)


def as_list(p):
    return list(zip(p.start.tolist(), p.part.tolist(), p.pitch.tolist(), p.duration.tolist()))


# part 0 melody, part 1 bass, part 2 doubles the first melody note; a chord, a 16th, an empty bar (bar 2)
PIECE = make_piece([(0, 0, 1, 60), (1, 0, 4, 48), (2, 0, 1, 60), (0, 1, 0.25, 62), (0, 1.25, 0.75, 64),
                    (0, 2, 2, 64), (0, 2, 2, 67), (1, 4, 4, 43), (0, 4, 4, 67), (0, 12, 2, 72)])


def test_round_trip(tok):
    rows = tok.encode(PIECE)
    assert rows.shape[1] == tok.n_fields
    assert (rows >= 0).all() and (rows < tok.vocab_sizes).all()
    assert rows[0].tolist() == tok.bos_row and rows[-1].tolist() == tok.eos_row
    assert [tok.is_end(r) for r in rows] == [False] * (len(rows) - 1) + [True]
    back = tok.decode(rows)
    assert as_list(back) == sorted(as_list(PIECE))
    assert back.bars.tolist() == PIECE.bars.tolist()


def test_pickup(tok):
    """A one-beat pickup comes back as a full bar with three beats of silence first."""
    piece = make_piece([(0, 0, 1, 60), (0, 1, 4, 64), (0, 5, 4, 65)], bars=[[0, 4, 4], [480, 4, 4], [2400, 4, 4]])
    back = tok.decode(tok.encode(piece))
    assert back.start.tolist() == [1440, 1920, 3840]
    assert back.bars.tolist() == [[0, 4, 4], [1920, 4, 4], [3840, 4, 4]]


def test_other_time_signatures(tok):
    """3/4, then 6/8, then 4/4 must survive, or be refused. Never silently changed."""
    piece = make_piece([(0, 0, 3, 60), (0, 3, 1.5, 62), (0, 4.5, 1.5, 64), (0, 6, 4, 65)],
                       bars=[[0, 3, 4], [1440, 6, 8], [2880, 4, 4]])
    if tok.time_signatures == [(4, 4)]:
        with pytest.raises(ValueError):
            tok.encode(piece)
        return
    back = tok.decode(tok.encode(piece))
    assert as_list(back) == as_list(piece)
    assert back.bars.tolist() == piece.bars.tolist()


def test_refuses_bad_bars(tok):
    notes = [(0, 0, 4, 60), (0, 4, 4, 60)]
    for bars in ([[0, 4, 4], [1920, 4, 4], [2400, 4, 4]],     # bar 1 is too short
                 [[0, 4, 4], [2400, 4, 4]],                   # bar 0 is too long
                 [[0, 7, 16]]):                               # time signature nobody supports
        with pytest.raises(ValueError):
            tok.encode(make_piece(notes, bars))


def test_decode_without_eos_or_with_padding(tok):
    rows = tok.encode(PIECE)
    assert as_list(tok.decode(rows[:-1])) == sorted(as_list(PIECE))
    assert as_list(tok.decode(np.concatenate([rows, [tok.pad_row] * 3]))) == sorted(as_list(PIECE))


def test_empty_piece(tok):
    rows = tok.encode(make_piece([]))
    assert rows.tolist() == [tok.bos_row, tok.eos_row]
    assert as_list(tok.decode(rows)) == []


def test_decode_random_rows(tok):
    """An untrained model writes nonsense. decode must not crash on it."""
    rng = np.random.default_rng(0)
    for _ in range(20):
        tok.decode(rng.integers(0, tok.vocab_sizes, size=(100, tok.n_fields)))
        music = rng.integers(3, tok.vocab_sizes, size=(100, tok.n_fields))   # MidiTok's special ids are 0, 1, 2
        tok.decode(music)


def test_save_load(tok, tmp_path):
    tok.save(tmp_path / "tok.json")
    again = type(tok).load(tmp_path / "tok.json")
    assert again.vocab_sizes == tok.vocab_sizes
    assert again.encode(PIECE).tolist() == tok.encode(PIECE).tolist()


def test_note_row_limits():
    tok = NoteRowTokenizer(MusicConfig(max_parts=1, max_bars=1, max_dur=4))
    back = tok.decode(tok.encode(make_piece([(0, 0.01, 3, 60), (1, 0, 1, 50), (0, 4, 1, 62)])))
    assert as_list(back) == [(0, 0, 60, TICKS_PER_BEAT)]   # snapped to the grid and shortened; the rest is dropped


def test_music_config():
    """Both kinds of tokenizer follow it: 8 slots per beat keep a 32nd note, and notes are cut at 4 beats."""
    music = MusicConfig(slots_per_beat=8, max_dur=32)
    piece = make_piece([(0, 0, 0.125, 60), (0, 0.125, 6, 62)])
    for tok in (NoteRowTokenizer(music), MidiTokTokenizer.create("REMI", music)):
        assert as_list(tok.decode(tok.encode(piece))) == [(0, 0, 60, 60), (60, 0, 62, 4 * TICKS_PER_BEAT)]
    with pytest.raises(ValueError):
        MusicConfig(slots_per_beat=7)
