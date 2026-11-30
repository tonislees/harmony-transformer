# Dummy tokenizer

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from shm.tokenizer import encode, decode, build_vocab

# two parts, two bars: melody (part 0) over a bass note (part 1)
notes = [(0, 0, 0, 60, 4), (0, 0, 4, 62, 4), (0, 0, 8, 64, 8), (1, 0, 0, 48, 16), (1, 1, 0, 43, 16), (0, 1, 0, 67, 16)]

tokens = encode(notes, key="C", mode="major")
header, back = decode(tokens)
print(tokens[:12], "...")
print("vocab size:", len(build_vocab([tokens])))
assert sorted(back) == sorted(notes), "round trip failed"
assert header == {"KEY": "C", "MODE": "major", "TS": "4/4"}
print("round trip OK")
