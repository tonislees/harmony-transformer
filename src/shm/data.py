"""Step 1: read a score file (.mxl / .musicxml) and turn it into a plain list of notes.

One note = five numbers:  (part, bar, pos, pitch, dur)
  part  = which instrument (0 = first instrument, 1 = second, ...)
  bar   = which bar it starts in (0 = first bar)
  pos   = which slot inside that bar it starts on (0 to 15, because a bar has 16 slots)
  pitch = how high the note is, as a MIDI number (60 = middle C)
  dur   = how many slots it lasts (4 slots = one beat)

The music21 library does the hard part: the XML only lists the notes in order, and music21
adds up the lengths to work out when each note starts (its "offset", counted in beats).

Pieces we cannot represent raise Skip(reason), so the dataset step can count why files were dropped.
"""
from music21 import converter, meter, note, chord, stream
from .config import SLOTS_PER_BEAT, SLOTS_PER_BAR, MAX_PARTS, MAX_OFF_GRID


class Skip(Exception):
    """This piece does not fit our format. The message says why."""


def on_grid(x):
    return abs(x * SLOTS_PER_BEAT - round(x * SLOTS_PER_BEAT)) < 1e-6


def pickup_shift(score):
    """If the piece starts with a short pickup bar, shift everything right so bar lines land on bar starts."""
    measures = score.parts[0].getElementsByClass(stream.Measure)
    if not measures:
        return 0.0
    first = measures[0].highestTime
    bar_len = SLOTS_PER_BAR / SLOTS_PER_BEAT
    return bar_len - first if 0 < first < bar_len else 0.0


def load_notes(path):
    """Read one file and return a sorted list of (part, bar, pos, pitch, dur). Raises Skip."""
    score = converter.parse(str(path))
    sigs = {ts.ratioString for ts in score.recurse().getElementsByClass(meter.TimeSignature)}
    if sigs != {"4/4"}:
        raise Skip("not 4/4" if sigs else "no time signature")
    if len(score.parts) > MAX_PARTS:
        raise Skip(f"more than {MAX_PARTS} parts")

    shift = pickup_shift(score)
    notes, off_grid, total = set(), 0, 0
    for part_number, part in enumerate(score.parts):
        flat = part.stripTies().flatten()                      # tied notes become one long note
        for item in flat.getElementsByClass([note.Note, chord.Chord]):
            if item.duration.isGrace or item.quarterLength == 0:
                continue                                       # ornaments: dropped
            start, length = float(item.offset) + shift, float(item.quarterLength)
            total += 1
            if not (on_grid(start) and on_grid(length)):
                off_grid += 1                                  # e.g. triplets: rounded below
            s = round(start * SLOTS_PER_BEAT)
            d = max(1, round(length * SLOTS_PER_BEAT))
            for p in item.pitches:
                notes.add((part_number, s // SLOTS_PER_BAR, s % SLOTS_PER_BAR, p.midi, d))
    if total == 0:
        raise Skip("no notes")
    if off_grid / total > MAX_OFF_GRID:
        raise Skip("too many notes off the grid")
    return sorted(notes)
