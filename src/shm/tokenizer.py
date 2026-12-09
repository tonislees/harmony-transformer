"""Step 2: notes <-> numbers.

One note = one row of 5 integers: [part, bar, pos, pitch, dur].
Each field has its own small "vocabulary" (its own embedding table in the model).
Every field has one extra id, PAD, used for "no note": it is the start row and the end/padding.
The first PAD row after the notes means "end of piece".
"""
from .config import MAX_PARTS, MAX_BARS, SLOTS_PER_BAR, MAX_DUR, SEQ_LEN

SIZES = [MAX_PARTS, MAX_BARS, SLOTS_PER_BAR, 128, MAX_DUR]   # how many real values each field has
VOCAB = [s + 1 for s in SIZES]                                # +1 for PAD
PAD_ROW = list(SIZES)                                         # PAD id = the last id of each field
MAX_NOTES = SEQ_LEN - 2                                       # room for the start row and one end row


def fit_notes(notes):
    """Sort notes and keep what fits. Returns (kept_notes, was_cut).
    Notes outside the supported parts/bars are dropped. If the piece is too long for SEQ_LEN,
    it is cut at a bar line, so the model never sees half a bar."""
    notes = sorted((n for n in notes if n[0] < MAX_PARTS and n[1] < MAX_BARS),
                   key=lambda n: (n[1], n[2], n[0], n[3]))       # by time, then part, then pitch
    if len(notes) <= MAX_NOTES:
        return notes, False
    first_cut_bar = notes[MAX_NOTES][1]                          # bar of the first note that does not fit
    kept = [n for n in notes if n[1] < first_cut_bar]
    return (kept if kept else notes[:MAX_NOTES]), True


def encode(notes):
    """list of (part, bar, pos, pitch, dur)  ->  SEQ_LEN rows of 5 ints."""
    kept, _ = fit_notes(notes)
    rows = [PAD_ROW] + [[part, bar, pos, pitch, min(dur, MAX_DUR) - 1]   # dur stored as 0..31
                        for part, bar, pos, pitch, dur in kept]
    return rows + [PAD_ROW] * (SEQ_LEN - len(rows))


def decode(rows):
    """rows of 5 ints -> list of (part, bar, pos, pitch, dur). Stops at the first PAD row after the start."""
    notes = []
    for row in rows[1:]:                                       # skip the start row
        if row[0] == PAD_ROW[0]:                               # PAD in the part field = end of piece
            break
        part, bar, pos, pitch, dur = row
        notes.append((part, bar, pos, pitch, dur + 1))
    return notes
