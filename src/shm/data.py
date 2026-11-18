"""Step 1: read a .mxl / .musicxml file and turn it into a plain list of notes.

A note is a tuple: (part, bar, pos, pitch, dur)
  part  = which instrument (0, 1, 2 ...)
  bar   = which bar it starts in (0 = first bar)
  pos   = grid slot inside the bar where it starts (0..15)
  pitch = MIDI number (60 = middle C)
  dur   = length in grid slots (4 = one beat)
"""
from music21 import converter
from .config import SLOTS_PER_BEAT, SLOTS_PER_BAR


def load_notes(path):
    score = converter.parse(str(path))
    notes = []
    for part_id, part in enumerate(score.parts):
        # .flatten() puts every note of the part on one timeline;
        # .offset is then "quarter notes (= beats) since the start".
        for n in part.flatten().notes:
            pitches = n.pitches if n.isChord else [n.pitch]     # a chord = several pitches at once
            start = round(float(n.offset) * SLOTS_PER_BEAT)      # start time in grid slots
            dur = max(1, round(float(n.quarterLength) * SLOTS_PER_BEAT))
            for p in pitches:
                notes.append((part_id, start // SLOTS_PER_BAR, start % SLOTS_PER_BAR, p.midi, dur))
    return notes
