"""Step 1: read a score file (.mxl) and turn it into a plain list of notes.

One note = five numbers:  (part, bar, pos, pitch, dur)
  part  = which instrument (0 = first instrument, 1 = second, ...)
  bar   = which bar it starts in (0 = first bar)
  pos   = which slot inside that bar it starts on (0 to 15, because a bar has 16 slots)
  pitch = how high the note is, as a MIDI number (60 = middle C)
  dur   = how many slots it lasts (4 slots = one beat)

The music21 library does the hard part: the XML only lists the notes in order, and music21
adds up the lengths to work out when each note starts (its "offset", counted in beats).
"""
from music21 import converter

SLOTS_PER_BEAT = 4
SLOTS_PER_BAR = 4 * SLOTS_PER_BEAT   # 4/4 only


def make_row(part_number, item, pitch):
    """Turn one note (as music21 sees it) into our five numbers."""
    start = round(float(item.offset) * SLOTS_PER_BEAT)                  # beats -> slots (1 beat = 4 slots)
    length = max(1, round(float(item.quarterLength) * SLOTS_PER_BEAT))  # beats -> slots, at least 1
    bar = start // SLOTS_PER_BAR                                        # whole bars before the start
    pos = start % SLOTS_PER_BAR                                         # slots left over inside the bar
    return (part_number, bar, pos, pitch.midi, length)


def load_notes(path):
    """Read one file and return a sorted list of (part, bar, pos, pitch, dur)."""
    score = converter.parse(str(path))      # music21 reads the file and works out every note's start time
    notes = set()                           # a set keeps each note only once (exact copies are dropped)

    for part_number, part in enumerate(score.parts):       # one instrument at a time
        for item in part.flatten().notes:                  # every note or chord of this instrument, in time order
            for pitch in item.pitches:                     # a note has 1 pitch, a chord has several
                notes.add(make_row(part_number, item, pitch))

    return sorted(notes)
