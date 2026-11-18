from shm.tokenizer import encode, decode, SIZES
from shm.config import SEQ_LEN

NOTES = [(0, 0, 0, 60, 16), (1, 0, 0, 48, 16), (0, 1, 4, 62, 4)]   # (part, bar, pos, pitch, dur)

def test_roundtrip():
    rows = encode(NOTES)
    assert len(rows) == SEQ_LEN and all(len(r) == 5 for r in rows)
    assert sorted(decode(rows)) == sorted(NOTES)      # same notes come back
