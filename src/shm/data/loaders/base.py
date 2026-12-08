import signal
import threading
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from tqdm import tqdm

from shm.config import DATA_DIR
from shm.data.piece import Piece, ticks_per_bar
from shm.data.piece_store import PieceStore, write_pieces


class PieceLoader(ABC):
    """Interface for all datasets: finds the score files and turns each one into a clean Piece.

    A dataset only says where its files are (paths) and how to read one (read). Cleaning is the same for all.
    """

    name: str           # short id, e.g. "pdmx"; set it in each subclass
    min_notes = 16      # pieces with fewer notes are skipped
    max_seconds = 60    # files that take longer to load are skipped (no limit on Windows)

    def __init__(self):
        self.skipped = Counter()   # why files were skipped in the last run of pieces(): {reason: how many}

    @abstractmethod
    def paths(self) -> list[Path]:
        """The files of this dataset that are on disk."""

    @abstractmethod
    def read(self, path: Path) -> Piece:
        """Used by load. Reads one file as it is, notes in any order. Raises ValueError(reason) if it is unusable."""

    def load(self, path: Path) -> Piece:
        """One file -> a clean Piece. Raises ValueError(reason) if we cannot use it."""
        piece = merge_split_bars(clean_notes(self.read(path)))
        if len(piece.pitch) < self.min_notes:
            raise ValueError("too few notes")
        piece.fill_pickup()        # only a check: raises if a bar has the wrong length
        return piece

    def try_load(self, path: Path) -> Piece | str:
        """Like load, but never fails: gives the reason as text if the file has to be skipped."""
        try:
            with time_limit(self.max_seconds):
                return self.load(path)
        except TooSlow:
            return f"took longer than {self.max_seconds} seconds"
        except ValueError as error:
            return str(error)
        except Exception as error:   # broken files can make the parser fail in any way
            return f"cannot read: {type(error).__name__}"

    def pieces(self, max_files: int | None = None, workers: int = 1) -> Iterator[tuple[Path, Piece]]:
        """Every usable (path, piece), one at a time. Files that fail are skipped and counted in self.skipped.

        workers: how many processes load files at the same time. The order of the pieces stays the same.
        With more than 1, a script must call this under `if __name__ == "__main__": `.
        """
        self.skipped.clear()
        paths = self.paths()[:max_files]
        pool = ProcessPoolExecutor(workers, mp_context=get_context("spawn")) if workers > 1 else None
        try:
            results = pool.map(self.try_load, paths) if pool else map(self.try_load, paths)
            for path, result in zip(paths, tqdm(results, desc=self.name, total=len(paths))):
                if isinstance(result, str):
                    self.skipped[result] += 1
                else:
                    yield path, result
        finally:
            if pool:
                pool.shutdown(cancel_futures=True)     # if we stop early, do not load the rest first

    def save(self, folder: Path, max_files: int | None = None, workers: int = 1) -> PieceStore:
        """Load every file and save the pieces in a new folder. Open it again later with PieceStore(folder).

        workers: see pieces().
        """
        pieces = ((relative_to_data(path), piece) for path, piece in self.pieces(max_files, workers))
        write_pieces(folder, pieces, self.skipped)
        return PieceStore(folder)


class TooSlow(BaseException):
    """Not a normal Exception, so that an `except Exception` inside a parser cannot swallow it."""


@contextmanager
def time_limit(seconds: float):
    """Raise TooSlow if the code inside takes too long. Does nothing on Windows or outside the main thread."""
    if not hasattr(signal, "SIGALRM") or threading.current_thread() is not threading.main_thread():
        yield
        return

    def stop(*_):
        raise TooSlow

    previous = signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def relative_to_data(path: Path) -> str:
    """<repo>/data/mxl/1/x.mxl -> mxl/1/x.mxl, so that a source has the same name on every computer."""
    return path.relative_to(DATA_DIR).as_posix() if path.is_relative_to(DATA_DIR) else str(path)


def clean_notes(piece: Piece) -> Piece:
    """Drop zero-length notes, sort by start, part, pitch, and keep only the longest of notes that share all three."""
    order = np.lexsort((-piece.duration, piece.pitch, piece.part, piece.start))   # last key counts most
    order = order[piece.duration[order] > 0]
    notes = np.stack([piece.part, piece.start, piece.duration, piece.pitch])[:, order]
    same_as_previous = (np.diff(notes[[0, 1, 3]], axis=1) == 0).all(axis=0)
    keep = np.concatenate([[True], ~same_as_previous])[:notes.shape[1]]
    part, start, duration, pitch = notes[:, keep]
    return replace(piece, part=part, start=start, duration=duration, pitch=pitch)


def merge_split_bars(piece: Piece) -> Piece:
    """Join bars that were cut in pieces, e.g., 3 beats before a repeat sign and 1 beat after it.

    A short bar takes in the next ones with the same time signature, as long as they fit in one full bar.
    """
    bars = piece.bars.tolist()
    music_end = (piece.start + piece.duration).max(initial=bars[-1][0])
    ends = [bar[0] for bar in bars[1:]] + [music_end]
    merged = []
    for bar, end in zip(bars, ends):
        if merged and bar[1:] == merged[-1][1:] and end - merged[-1][0] <= ticks_per_bar(*bar[1:]):
            continue
        merged.append(bar)
    return replace(piece, bars=np.array(merged))
