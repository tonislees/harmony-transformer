"""Step 3: notes -> MusicXML file (that you can open in MuseScore)."""
from music21 import stream, note
from .config import SLOTS_PER_BEAT, SLOTS_PER_BAR


def write_musicxml(notes, path):
    score = stream.Score()
    parts = {}                                            # one music21 Part per instrument id
    for part_id, bar, pos, pitch, dur in notes:
        if part_id not in parts:
            parts[part_id] = stream.Part()
            score.insert(0, parts[part_id])
        start_slots = bar * SLOTS_PER_BAR + pos
        n = note.Note(pitch)
        n.quarterLength = dur / SLOTS_PER_BEAT            # slots -> beats
        parts[part_id].insert(start_slots / SLOTS_PER_BEAT, n)
    score.write("musicxml", fp=str(path))
