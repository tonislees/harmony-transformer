from fractions import Fraction
from pathlib import Path
from typing import Self

import numpy as np
import torch
from music21 import meter, note, stream

from shm.config import Config
from shm.data.piece import TICKS_PER_BEAT, Piece
from shm.model import SHM
from shm.tokenizers.base import SymMusicTokenizer
from shm.tokenizers.factory import load_tokenizer


class Composer:
    """Writes new music with a trained model:

        composer = Composer.load(DATA_DIR / "runs/default")
        piece = composer.compose(temperature=0.9)
    """

    def __init__(self, model: SHM, tok: SymMusicTokenizer):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device)
        self.tok = tok

    @classmethod
    def load(cls, folder: Path) -> Self:
        """The best model of a run, from the folder where Coach saved it."""
        folder = Path(folder)
        tok = load_tokenizer(folder / "tokenizer.json")
        model = SHM(tok.vocab_sizes, tok.pad_row, Config.load(folder / "config.json"))
        model.load_state_dict(torch.load(folder / "model.pt", map_location="cpu"))
        return cls(model, tok)

    @torch.no_grad()
    def compose(self, temperature: float = 1.0, start: Piece | None = None) -> Piece:
        """Write one piece, row by row, until the model says it is over or the sequence is full.

        temperature: below 1 = safer and more repetitive, above 1 = wilder. Must be more than 0.
        start: music to continue, it comes back as the first part of the piece. Does not work with MMM, which writes
            the parts one after another.
        """
        if temperature <= 0:
            raise ValueError(f"temperature must be more than 0, got {temperature}")
        self.model.eval()                                    # no dropout
        first_rows = [self.tok.bos_row] if start is None else self.tok.encode(start)[:-1].tolist()   # no end row
        if len(first_rows) >= self.model.config.seq_len:
            raise ValueError(f"the start is too long: {len(first_rows)} rows, the model can handle "
                             f"{self.model.config.seq_len}")
        rows = torch.tensor([first_rows], device=self.device)   # (1, time, n_fields)
        while rows.shape[1] < self.model.config.seq_len:
            row = self.pick_row(rows, temperature)
            if row is None:
                break
            rows = torch.cat([rows, row], dim=1)
        return self.tok.decode(rows[0].cpu().numpy())

    def pick_row(self, rows: torch.Tensor, temperature: float) -> torch.Tensor | None:
        """Pick the fields of the next row one after another. None if the piece is over."""
        h = self.model.hidden(rows)[:, -1]                   # vector summarising everything so far
        row: list[torch.Tensor] = []
        for k in range(self.tok.n_fields):
            probs = torch.softmax(self.model.field_logits(h, row, k) / temperature, dim=-1)
            row.append(torch.multinomial(probs, 1)[:, 0])    # random pick, weighted by probability
            if self.tok.is_end(row):
                return None
        return torch.stack(row, dim=-1)[:, None]             # (1, 1, n_fields)


def write_musicxml(piece: Piece, path: str | Path) -> None:
    """Piece -> MusicXML file (that you can open in MuseScore). All bars must be full."""
    score = stream.Score()
    for number in np.unique(piece.part):
        part = stream.Part()
        previous = None
        for tick, *signature in piece.bars.tolist():
            if signature != previous:
                part.insert(Fraction(tick, TICKS_PER_BEAT), meter.TimeSignature("{}/{}".format(*signature)))
            previous = signature
        mine = piece.part == number
        for start, duration, pitch in zip(piece.start[mine].tolist(), piece.duration[mine].tolist(),
                                          piece.pitch[mine].tolist()):
            part.insert(Fraction(start, TICKS_PER_BEAT),
                        note.Note(pitch, quarterLength=Fraction(duration, TICKS_PER_BEAT)))
        score.insert(0, part)
    score.write("musicxml", fp=str(path))
