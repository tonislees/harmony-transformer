"""Step 8: check what a trained model writes.  Run:  python -m shm.eval
      python -m shm.eval --run big --pieces 50 --temperature 0.9
The results are printed and saved in data/runs/<run>/eval.json.

To add a measurement: write a function Piece -> float and add it to METRICS. NaN = not possible for this piece.
"""
import argparse
import json
import tempfile
from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np
import torch
from music21 import converter
from torch.utils.data import DataLoader
from tqdm import tqdm

from shm.composer import Composer, write_musicxml
from shm.config import DATA_DIR, Config
from shm.data.dataset import SegmentDataset, make_batch
from shm.data.piece import TICKS_PER_BEAT, Piece
from shm.data.piece_store import PieceStore
from shm.data.segments import cut_segments
from shm.data.split import split_pieces


MAJOR_SCALE = np.array([0, 2, 4, 5, 7, 9, 11])   # semitones above the first note
SLOT = TICKS_PER_BEAT // 4                       # a 16th note


def n_bars(piece: Piece) -> float:
    return len(piece.bars)


def n_parts(piece: Piece) -> float:
    return len(np.unique(piece.part))


def notes_per_bar(piece: Piece) -> float:
    return len(piece.pitch) / len(piece.bars)


def pitch_class_entropy(piece: Piece) -> float:
    """How spread out the 12 note names are: 0 = only one is used, 3.58 = all equally often."""
    counts = np.bincount(piece.pitch % 12, minlength=12)     # count each of the 12 note names (C, C#, ...)
    shares = counts[counts > 0] / counts.sum()
    return float(np.sum(shares * np.log2(1 / shares)))


def scale_consistency(piece: Piece) -> float:
    """The share of notes that fit the best matching major scale (the natural minor scales have the same notes).

    Random notes get about 0.6, not 0.
    """
    return max(float(np.isin((piece.pitch - tonic) % 12, MAJOR_SCALE).mean()) for tonic in range(12))


def groove_consistency(piece: Piece) -> float:
    """How similar the rhythm of neighbouring bars is: the share of 16th slots where both or neither start a note.

    Nearly empty bars are similar too, so look at notes per bar as well. NaN if no neighbours have the same length.
    """
    starts = piece.bars[:, 0]
    bar = np.searchsorted(starts, piece.start, side="right") - 1
    slot = (piece.start - starts[bar]) // SLOT
    bar_slots = piece.bars[:, 1] * 16 // piece.bars[:, 2]    # 4/4 -> 16, 6/8 -> 12
    rhythm = np.zeros((len(starts), max(bar_slots.max(), slot.max() + 1)), dtype=bool)
    rhythm[bar, slot] = True
    similar = [1 - (rhythm[i] != rhythm[i + 1]).sum() / bar_slots[i]
               for i in range(len(starts) - 1) if bar_slots[i] == bar_slots[i + 1]]
    return float(np.mean(similar)) if similar else float("nan")


def clash_share(piece: Piece) -> float:
    """Of all note pairs from different parts that sound together: the share that is a semitone apart.

    One or more octaves plus a semitone count too. NaN if the parts never sound together.
    """
    end = piece.start + piece.duration
    together = (piece.start[:, None] < end) & (piece.start < end[:, None]) & (piece.part[:, None] < piece.part)
    first, second = np.nonzero(together)
    distance = np.abs(piece.pitch[first] - piece.pitch[second])
    return float((distance % 12 == 1).mean()) if len(distance) else float("nan")


# Each one is averaged over the generated and over the real pieces. Closer to real is better, not higher.
# They only get pieces with at least one note.
METRICS: dict[str, Callable[[Piece], float]] = {
    "bars": n_bars,
    "parts": n_parts,
    "notes per bar": notes_per_bar,
    "pitch class entropy": pitch_class_entropy,
    "scale consistency": scale_consistency,
    "groove consistency": groove_consistency,
    "clashes between parts": clash_share,
}


def is_valid(piece: Piece) -> bool:
    """Does the piece have notes, and can we write it to MusicXML and read it back?"""
    if len(piece.pitch) == 0:
        return False
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "piece.musicxml"
        try:
            write_musicxml(piece, path)
            converter.parse(path, forceSource=True, storePickle=False)
            return True
        except Exception:   # music21 can fail in any way
            return False


def average_metrics(pieces: list[Piece]) -> dict[str, float]:
    """The average of every metric over the pieces that have notes. NaN if it is not possible for any of them."""
    averages = {}
    for name, metric in METRICS.items():
        values = np.array([metric(p) for p in pieces if len(p.pitch)])
        values = values[~np.isnan(values)]
        averages[name] = float(values.mean()) if len(values) else float("nan")
    return averages


@torch.no_grad()
def loss_per_note(composer: Composer, data: SegmentDataset, batch_size: int = 32) -> float:
    """The loss on all of data, divided by its number of notes (not rows), so that tokenizers can be compared.

    REMI needs about 4 tokens per note and note_row 1 row, so their losses per row are not comparable.
    """
    composer.model.eval()                                                   # no dropout
    loader = DataLoader(data, batch_size, collate_fn=partial(make_batch, pad_row=composer.tok.pad_row))
    total = 0.0
    for batch in tqdm(loader, desc="loss", leave=False):
        batch = batch.to(composer.device)
        total += composer.model.loss(batch[:, :-1], batch[:, 1:], reduction="sum").item()
    return total / data.notes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="default", help="name of the run, a folder in data/runs")
    parser.add_argument("--pieces", type=int, default=20, help="how many pieces to generate")
    parser.add_argument("--temperature", type=float, default=1.0, help="below 1 = safer, above 1 = wilder")
    args = parser.parse_args()

    folder = DATA_DIR / "runs" / args.run
    composer = Composer.load(folder)
    store = PieceStore(DATA_DIR / "pieces/pdmx")
    config = Config.load(folder / "config.json")
    validation_loss = loss_per_note(composer, SegmentDataset(split_pieces(store, "validation"), composer.tok, config))
    generated = [composer.compose(args.temperature) for _ in tqdm(range(args.pieces), desc="composing", leave=False)]
    real = [segment for piece in split_pieces(store, "test")      # music the model has never seen
            for segment in cut_segments(piece, config)]

    valid = sum(map(is_valid, generated)) / len(generated)
    generated_averages, real_averages = average_metrics(generated), average_metrics(real)
    print(f"validation loss per note: {validation_loss:.3f}")
    print(f"valid: {valid:.2f} of {len(generated)} generated pieces")
    print(f"{'':24}{'generated':>10}{'real':>10}")
    for name, value in generated_averages.items():
        print(f"{name:24}{value:10.2f}{real_averages[name]:10.2f}")
    results = {"validation loss per note": validation_loss, "valid": valid, "pieces": args.pieces,
               "temperature": args.temperature, "generated": generated_averages, "real": real_averages}
    (folder / "eval.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
