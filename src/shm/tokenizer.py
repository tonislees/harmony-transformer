"""Step 2: notes <-> numbers.

One note = one row of 5 integers: [part, bar, pos, pitch, dur].
Each field has its own small "vocabulary" (its own embedding table in the model).
Every field has one extra id, PAD, used for "no note": it is the start row and the end/padding.
"""
from .config import MAX_PARTS, MAX_BARS, SLOTS_PER_BAR, MAX_DUR, SEQ_LEN

SIZES = [MAX_PARTS, MAX_BARS, SLOTS_PER_BAR, 128, MAX_DUR]   # how many real values each field has
VOCAB = [s + 1 for s in SIZES]                                # +1 for PAD
PAD_ROW = list(SIZES)                                         # PAD id = the last id of each field


def encode(notes):
    """list of (part, bar, pos, pitch, dur)  ->  SEQ_LEN rows of 5 ints."""
    rows = [PAD_ROW]                                           # row 0 = start marker
    for part, bar, pos, pitch, dur in sorted(notes, key=lambda n: (n[1], n[2], n[0], n[3])):
        if part >= MAX_PARTS or bar >= MAX_BARS:               # outside what we support: skip
            continue
        rows.append([part, bar, pos, pitch, min(dur, MAX_DUR) - 1])   # dur stored as 0..31
    rows = rows[:SEQ_LEN]
    rows += [PAD_ROW] * (SEQ_LEN - len(rows))                  # pad up to a fixed length
    return rows


def decode(rows):
    """rows of 5 ints -> list of (part, bar, pos, pitch, dur). Stops at the first PAD row after the start."""
    notes = []
    for row in rows[1:]:                                       # skip the start row
        if row[0] == PAD_ROW[0]:                               # PAD in the part field = end of piece
            break
        part, bar, pos, pitch, dur = row
        notes.append((part, bar, pos, pitch, dur + 1))
    return notes
