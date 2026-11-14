"""Count score files under data/ and print a few basics."""
import glob
import os
from collections import Counter

DATA = os.path.join(os.path.dirname(__file__), "..", "data")

counts = Counter()
for p in glob.glob(os.path.join(DATA, "**", "*"), recursive=True):
    if os.path.isfile(p):
        counts[os.path.splitext(p)[1].lower()] += 1
print("files by extension:", dict(counts))

mids = glob.glob(os.path.join(DATA, "**", "*.mid"), recursive=True)[:20]
if mids:
    from symusic import Score
    for p in mids:
        s = Score(p)
        print(os.path.basename(p), "tracks:", len(s.tracks), "notes:", sum(len(t.notes) for t in s.tracks))
