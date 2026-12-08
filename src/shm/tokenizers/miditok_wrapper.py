import json
from pathlib import Path
from typing import Self

import miditok
import numpy as np
from symusic import Note, Score, TimeSignature, Track
from symusic.core import ScoreTick

from shm.config import Config
from shm.data.piece import TICKS_PER_BEAT, Piece, make_bars
from shm.tokenizers.base import SymMusicTokenizer

VELOCITY = 64   # how hard a note is played. MidiTok wants one, Piece has none
# With time signatures on, PerTok decodes wrong barlines and CPWord crashes on imperfect model output.
# Structured has no time signatures at all.
FOUR_FOUR_ONLY = {"PerTok", "CPWord", "Structured"}


class MidiTokTokenizer(SymMusicTokenizer):
    """Any MidiTok format except MuMIDI, picked by name:

        MidiTokTokenizer.create("REMI")
        MidiTokTokenizer.create("MMM", base_tokenizer="REMI")

    Most formats merge tracks that share a MIDI program (instrument sound), so Violin I and II would become one.
    To keep them apart we store the part number as the program: "Program_1" means part 1, not an instrument.
    """

    name = "miditok"

    def __init__(self, tok: miditok.MusicTokenizer):
        """Wraps a ready MidiTok tokenizer. Usually you want create() instead."""
        if isinstance(tok, miditok.MuMIDI):
            raise ValueError("MuMIDI is not supported: without velocities its rows have uneven lengths, "
                             "and its decoder crashes on imperfect model output")
        assert tok.config is not None             # MidiTok always fills it in, but its type hints allow None
        if not (tok.one_token_stream and tok.config.use_programs):
            raise ValueError("MidiTok must give one sequence per piece with parts in it: set use_programs=True")
        self.tok = tok
        self.config: miditok.TokenizerConfig = tok.config

    @classmethod
    def create(cls, format_name: str, config: Config = Config(), **settings) -> Self:
        """format_name = a MidiTok class name. settings = extra miditok.TokenizerConfig options, they win over ours.

        config.max_bars is not used: MidiTok formats have no limit we need to set.
        """
        if config.max_dur % config.slots_per_beat:
            raise ValueError(f"MidiTok needs max_dur to be a whole number of beats, got {config.max_dur} slots")
        defaults = dict(
            special_tokens=["PAD", "BOS", "EOS"],
            use_programs=True,                                         # keep the parts, all in one sequence
            programs=list(range(config.max_parts)),                    # notes in later parts are dropped
            # {(from beat, to beat): slots per beat}
            beat_res={(0, config.max_dur // config.slots_per_beat): config.slots_per_beat},
            use_velocities=False,                                      # Piece has no loudness,
            use_tempos=False,                                          # and no tempo
            use_time_signatures=format_name not in FOUR_FOUR_ONLY,
            time_signature_range={4: [1, 2, 3, 4, 5, 6], 8: [3, 6, 9, 12]},   # {denominator: numerators}
        )
        return cls(getattr(miditok, format_name)(miditok.TokenizerConfig(**(defaults | settings))))

    @property
    def vocab_sizes(self) -> list[int]:
        sizes = self.tok.len
        return sizes if isinstance(sizes, list) else [sizes]

    def _special_row(self, token: str) -> list[int]:
        vocab = self.tok.vocab
        return [v[token] for v in (vocab if isinstance(vocab, list) else [vocab])]

    @property
    def bos_row(self) -> list[int]:
        return self._special_row("BOS_None")

    @property
    def eos_row(self) -> list[int]:
        return self._special_row("EOS_None")

    @property
    def pad_row(self) -> list[int]:
        return self._special_row("PAD_None")

    @property
    def time_signatures(self) -> list[tuple[int, int]]:
        return self.tok.time_signatures if self.config.use_time_signatures else [(4, 4)]

    def piece_to_rows(self, piece: Piece) -> np.ndarray:
        seq = self.tok.encode(to_score(piece)) if len(piece.pitch) else miditok.TokSequence()
        assert isinstance(seq, miditok.TokSequence)
        return np.array(seq.ids, dtype=np.int64).reshape(-1, self.n_fields)

    def rows_to_piece(self, rows: np.ndarray) -> Piece:
        if len(rows) == 0:
            return to_piece(Score(TICKS_PER_BEAT))
        return to_piece(self.tok.decode(rows if self.tok.is_multi_voc else rows[:, 0]))

    def save(self, path: Path) -> None:
        self.tok.save(path)

    @classmethod
    def load(cls, path: Path) -> Self:
        format_name = json.loads(Path(path).read_text())["tokenization"]
        return cls(getattr(miditok, format_name)(params=path))


def to_score(piece: Piece) -> ScoreTick:
    """Piece (with full bars) -> symusic Score, one track per part."""
    score = Score(TICKS_PER_BEAT)
    previous = None
    for tick, *signature in piece.bars.tolist():
        if signature != previous:                  # MIDI only stores the changes
            score.time_signatures.append(TimeSignature(tick, *signature))
        previous = signature
    for part in np.unique(piece.part):
        mine = piece.part == part
        track = Track(program=int(part))
        track.notes = Note.from_numpy(
            time=piece.start[mine].astype(np.int32),
            duration=piece.duration[mine].astype(np.int32),
            pitch=piece.pitch[mine].astype(np.int8),
            velocity=np.full(mine.sum(), VELOCITY, dtype=np.int8),
        )
        score.tracks.append(track)
    return score


def to_piece(score: ScoreTick) -> Piece:
    """symusic Score -> Piece. The program of each track is the part number."""
    columns = [np.zeros((4, 0), dtype=np.int64)]   # so that a score with no notes works too
    for track in score.tracks:
        n = track.notes.numpy()
        columns.append(np.stack([np.full(len(n["time"]), track.program), n["time"], n["duration"], n["pitch"]]))
    part, start, duration, pitch = np.concatenate(columns, axis=1).astype(np.int64)
    order = np.lexsort((pitch, part, start))       # last key counts most: start, then part, then pitch
    tpq = score.ticks_per_quarter
    start, duration = start * TICKS_PER_BEAT // tpq, duration * TICKS_PER_BEAT // tpq
    signatures = [(t.time * TICKS_PER_BEAT // tpq, t.numerator, t.denominator) for t in score.time_signatures]
    return Piece(part=part[order], start=start[order], duration=duration[order], pitch=pitch[order],
                 bars=make_bars((start + duration).max(initial=0), signatures or [(0, 4, 4)]))
