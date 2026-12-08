import json
import shutil
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from shm.data.piece import TICKS_PER_BEAT, Piece

ROW_WIDTHS = {"notes": 4, "bars": 3, "keys": 3, "instruments": 1}   # each .bin file, and how many numbers one row has


class PieceStore:
    """Pieces saved in a folder. Use it like a list: store[3] is a Piece, len(store) is how many there are.

    All pieces are glued together in a few big files: notes.bin, bars.bin, ... info.json says where each one ends,
    which file it came from (store.sources[3]), and why files were skipped (store.skipped).
    Pieces are read from disk when you ask for them, so a store can be bigger than memory.
    """

    def __init__(self, folder: Path):
        folder = Path(folder)
        info = json.loads((folder / "info.json").read_text())
        if info["ticks_per_beat"] != TICKS_PER_BEAT:
            raise ValueError(f"{folder} uses {info['ticks_per_beat']} ticks per beat, the code uses {TICKS_PER_BEAT}")
        self.sources: list[str] = info["sources"]
        self.skipped: dict[str, int] = info["skipped"]
        self.ends: dict[str, list[int]] = info["ends"]
        self.data = {name: open_rows(folder / f"{name}.bin", width) for name, width in ROW_WIDTHS.items()}

    def __len__(self) -> int:
        return len(self.sources)

    def __getitem__(self, i: int) -> Piece:
        i = range(len(self))[i]   # allows store[-1] and raises IndexError past the end
        rows = {}
        for name, ends in self.ends.items():
            first = ends[i - 1] if i > 0 else 0
            rows[name] = np.array(self.data[name][first:ends[i]], dtype=np.int64)
        part, start, duration, pitch = rows["notes"].T
        return Piece(part, start, duration, pitch,
                     bars=rows["bars"], keys=rows["keys"], instruments=rows["instruments"][:, 0])


def open_rows(path: Path, width: int) -> np.ndarray:
    if path.stat().st_size == 0:   # memmap cannot open an empty file
        return np.zeros((0, width), dtype=np.int32)
    return np.memmap(path, dtype=np.int32, mode="r").reshape(-1, width)


def write_pieces(folder: Path, pieces: Iterable[tuple[str, Piece]], skipped: dict[str, int]) -> None:
    """Save (source, piece) pairs in a new folder, one at a time. `skipped` is read at the end, so it can still fill up.

    Writes to "<folder>.partial" first, so a run stopped halfway never looks finished.
    """
    folder = Path(folder)
    if folder.exists():
        raise FileExistsError(f"{folder} already exists, delete it first to make it again")
    partial = folder.with_name(folder.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)

    sources = []
    ends = {name: [] for name in ROW_WIDTHS}
    files = {name: open(partial / f"{name}.bin", "wb") for name in ROW_WIDTHS}
    try:
        for source, p in pieces:
            sources.append(source)
            rows = {"notes": np.stack([p.part, p.start, p.duration, p.pitch], axis=1),
                    "bars": p.bars, "keys": p.keys, "instruments": p.instruments}
            for name, array in rows.items():
                files[name].write(array.astype(np.int32).tobytes())
                ends[name].append(len(array) + (ends[name][-1] if ends[name] else 0))
    finally:
        for file in files.values():
            file.close()
    if not sources:
        raise ValueError(f"no usable pieces, skipped: {dict(skipped)}")
    (partial / "info.json").write_text(json.dumps({
        "ticks_per_beat": TICKS_PER_BEAT, "skipped": dict(skipped), "sources": sources, "ends": ends}))
    partial.rename(folder)
