"""Open one real song and print what's inside.

Usage:
    python scripts/peek.py              # picks the first .mxl it finds under data/
    python scripts/peek.py path/to/song.mxl
"""
import glob
import os
import sys
from music21 import converter, meter, key

DATA = os.path.join(os.path.dirname(__file__), "..", "data")

if len(sys.argv) > 1:
    path = sys.argv[1]
else:
    path = next(iter(glob.iglob(os.path.join(DATA, "**", "*.mxl"), recursive=True)), None)
    if path is None:
        sys.exit("no .mxl files found under data/ - extract mxl.tar.gz inside data/ first")

print("file:", path)
score = converter.parse(path)

ts = score.recurse().getElementsByClass(meter.TimeSignature).first()
ks = score.recurse().getElementsByClass(key.KeySignature).first()
print("time signature:", ts.ratioString if ts else "?")
print("key:", ks.asKey() if ks else "?")
print("parts:", len(score.parts))

for part in score.parts:
    notes = list(part.recurse().notes)  # notes and chords
    print(f"\n--- {part.partName or 'unnamed part'}: {len(notes)} notes ---")
    for n in notes[:12]:
        bar = n.measureNumber
        beat = n.beat
        length = n.quarterLength  # 1.0 = one beat (a quarter note)
        if n.isChord:
            pitch = "+".join(p.nameWithOctave for p in n.pitches)
        else:
            pitch = n.pitch.nameWithOctave
        print(f"bar {bar:>3}  beat {beat:<5}  {pitch:<12} length {length} beats")
