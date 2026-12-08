"""Step 8: simple checks.  Run:  python -m shm.eval
- validity: can we write the piece to MusicXML and read it back?
- pitch class entropy: how spread out the 12 note names are (compare generated vs real; close = good).
"""
import math
from collections import Counter
from music21 import converter
from .data.dataset import get_data
from .decoder import write_musicxml
from .generate import load_model, generate_notes
from shm.tokenizers.base import decode


def pitch_class_entropy(notes):
    counts = Counter(n[3] % 12 for n in notes)               # count each of the 12 note names (C, C#, ...)
    total = sum(counts.values())
    return -sum(c / total * math.log2(c / total) for c in counts.values()) if total else 0.0


def is_valid(notes, path="output/_check.musicxml"):
    try:
        write_musicxml(notes, path)
        converter.parse(path)
        return True
    except Exception:
        return False


def main(n=20):
    model = load_model()
    pieces = [generate_notes(model) for _ in range(n)]
    pieces = [p for p in pieces if p]
    valid = sum(is_valid(p) for p in pieces)
    gen_pce = sum(map(pitch_class_entropy, pieces)) / max(1, len(pieces))
    real = [decode(r.tolist()) for r in get_data()[:n]]
    real_pce = sum(map(pitch_class_entropy, real)) / len(real)
    print(f"valid: {valid}/{n}   pitch class entropy generated {gen_pce:.2f} vs real {real_pce:.2f}")


if __name__ == "__main__":
    import os; os.makedirs("output", exist_ok=True)
    main()
