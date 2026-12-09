from shm.tokenizer import encode, decode, fit_notes, MAX_NOTES, PAD_ROW
from shm.config import SEQ_LEN

# two parts, two bars: melody (part 0) over a bass note (part 1)
NOTES = [(0, 0, 0, 60, 4), (0, 0, 4, 62, 4), (0, 0, 8, 64, 8), (1, 0, 0, 48, 16), (1, 1, 0, 43, 16), (0, 1, 0, 67, 16)]


def test_round_trip():
    rows = encode(NOTES)
    assert len(rows) == SEQ_LEN and rows[0] == PAD_ROW
    assert sorted(decode(rows)) == sorted(NOTES)


def test_long_piece_is_cut_at_a_bar_line():
    notes = [(0, bar, pos, 60, 1) for bar in range(16) for pos in range(16)]   # 256 notes, too many
    kept, cut = fit_notes(notes)
    assert cut and len(kept) <= MAX_NOTES
    assert len(kept) % 16 == 0                                                  # only whole bars kept
    assert decode(encode(notes))[-1][1] == kept[-1][1]
