"""Step 8: compare SHM with the floor models and with real held-out pieces.

Run:  SHM_SOURCE=bach python -m shm.eval      (SHM_EVAL_N=100 pieces per model by default)

For every model it generates N pieces and measures:
  bits/note        loss on the held-out pieces (lower = better; real music has no value here)
  opens            share of pieces written to MusicXML and read back without error (stand-in for "MuseScore opens it")
  exact round trip share read back with exactly the same notes (fails on overlapping notes inside one part)
  order errors     share of notes that start earlier than the note before them (real data: 0)
  pitch-class entropy, scale consistency, polyphony, empty-beat rate:
                   closer to the real held-out pieces = better, not higher or lower
  copied 8-grams   share of 8-note runs that also appear in the training data (high = copying)
Writes output/eval_results.md, three sample MusicXML files per model and a piano-roll figure.
"""
import math
import os
import tempfile
from collections import Counter
from pathlib import Path
import torch
from .config import SLOTS_PER_BAR, SLOTS_PER_BEAT
from .dataset import get_data
from .decoder import write_musicxml
from .data import load_notes
from .floor import Floor
from .generate import load_model, generate_notes
from .tokenizer import decode
from .train import bits_per_note

OUT = Path("output")
MAJOR = [0, 2, 4, 5, 7, 9, 11]          # the natural minor scale uses the same 7 notes as its relative major


def pitch_class_entropy(notes):
    counts = Counter(n[3] % 12 for n in notes)
    total = sum(counts.values())
    return -sum(c / total * math.log2(c / total) for c in counts.values())


def scale_consistency(notes):
    """Largest share of notes that fit one major/minor scale."""
    pcs = [n[3] % 12 for n in notes]
    return max(sum((p - root) % 12 in MAJOR for p in pcs) for root in range(12)) / len(pcs)


def timeline(notes):
    """For every grid slot, the set of pitches sounding."""
    end = max(n[1] * SLOTS_PER_BAR + n[2] + n[4] for n in notes)
    slots = [set() for _ in range(end)]
    for part, bar, pos, pitch, dur in notes:
        s = bar * SLOTS_PER_BAR + pos
        for t in range(s, s + dur):
            slots[t].add(pitch)
    return slots


def polyphony(notes):
    sizes = [len(s) for s in timeline(notes) if s]
    return sum(sizes) / len(sizes)


def empty_beat_rate(notes):
    slots = timeline(notes)
    beats = [slots[i:i + SLOTS_PER_BEAT] for i in range(0, len(slots), SLOTS_PER_BEAT)]
    return sum(not any(b) for b in beats) / len(beats)


def order_errors(notes):
    starts = [(n[1], n[2]) for n in notes]
    return sum(b < a for a, b in zip(starts, starts[1:])) / max(1, len(starts) - 1)


def ngrams(notes, n=8):
    """8-note runs, described relative to their first note so a shifted copy still matches."""
    out = set()
    for i in range(len(notes) - n + 1):
        b0 = notes[i][1]
        out.add(tuple((p, b - b0, pos, pitch, d) for p, b, pos, pitch, d in notes[i:i + n]))
    return out


def round_trip(notes):
    """(opens, exact): the file is written and read back without error / with exactly the same notes."""
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "x.musicxml"
        try:
            write_musicxml(notes, path)
            back = load_notes(path)
        except Exception:
            return False, False
        return True, set(back) == set(notes)


def describe(pieces, train_grams):
    pieces = [p for p in pieces if p]
    mean = lambda f: sum(map(f, pieces)) / len(pieces)
    grams = [ngrams(p) for p in pieces]
    trips = [round_trip(p) for p in pieces]
    copied = sum(len(g & train_grams) for g in grams) / max(1, sum(map(len, grams)))
    return {
        "pieces": len(pieces),
        "opens": sum(t[0] for t in trips) / len(trips),
        "exact round trip": sum(t[1] for t in trips) / len(trips),
        "order errors": mean(order_errors),
        "notes/piece": mean(len),
        "pitch-class entropy": mean(pitch_class_entropy),
        "scale consistency": mean(scale_consistency),
        "polyphony": mean(polyphony),
        "empty-beat rate": mean(empty_beat_rate),
        "copied 8-grams": copied,
    }


def piano_roll(examples, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(examples), 1, figsize=(10, 2.2 * len(examples)), sharex=True)
    colors = ["#2a6fdb", "#e07a1f", "#2e9e5b", "#b03a8c"]
    for ax, (name, notes) in zip(axes, examples):
        for part, bar, pos, pitch, dur in notes:
            ax.barh(pitch, dur / SLOTS_PER_BEAT, left=(bar * SLOTS_PER_BAR + pos) / SLOTS_PER_BEAT,
                    height=0.8, color=colors[part % 4])
        for x in range(0, 16 * 4 + 1, 4):
            ax.axvline(x, color="#ccc", lw=0.5, zorder=0)
        ax.set_title(name, loc="left", fontsize=10)
        ax.set_ylabel("pitch")
    axes[-1].set_xlabel("beat (bar lines every 4 beats; colour = part)")
    axes[-1].set_xlim(0, 32)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main(n=int(os.environ.get("SHM_EVAL_N", 100))):
    OUT.mkdir(exist_ok=True)
    data = get_data()
    train, held = data["train"], data["held"]
    train_grams = set().union(*(ngrams(decode(r.tolist())) for r in train))
    g = torch.Generator().manual_seed(0)
    torch.manual_seed(0)

    model = load_model()
    unigram, markov = Floor(train, "unigram"), Floor(train, "markov")
    real = [decode(r.tolist()) for r in held]
    samples = {
        "Floor: unigram": [unigram.generate_notes(g) for _ in range(n)],
        "Floor: Markov": [markov.generate_notes(g) for _ in range(n)],
        "SHM v0": [generate_notes(model, generator=g) for _ in range(n)],
        "Real (held-out)": real,
    }
    bits = {"Floor: unigram": unigram.bits_per_note(held), "Floor: Markov": markov.bits_per_note(held),
            "SHM v0": bits_per_note(model, held, "cpu"), "Real (held-out)": None}

    rows = {name: describe(p, train_grams) for name, p in samples.items()}
    names = list(rows)
    keys = ["bits/note"] + list(rows[names[0]])
    lines = ["| Metric | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for k in keys:
        vals = [bits[m] if k == "bits/note" else rows[m][k] for m in names]
        fmt = lambda v: "–" if v is None else (f"{v:.0f}" if k in ("pieces", "notes/piece") else f"{v:.2f}")
        lines.append(f"| {k} | " + " | ".join(map(fmt, vals)) + " |")
    table = "\n".join(lines)
    print(table)
    (OUT / "eval_results.md").write_text(
        f"Data: {data['counts']}\nTrain pieces {len(train)}, held-out pieces {len(held)}, generated per model {n}\n\n{table}\n")

    for name, pieces in samples.items():
        slug = name.split("(")[0].strip().lower().replace(": ", "_").replace(" ", "_")
        for i, p in enumerate([p for p in pieces if p][:3]):
            write_musicxml(p, OUT / f"{slug}_{i}.musicxml")
    piano_roll([(name, [x for x in pieces if x][0]) for name, pieces in samples.items()],
               OUT / "piano_rolls.png")


if __name__ == "__main__":
    main()
