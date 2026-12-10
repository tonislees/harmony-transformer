import csv
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np
from music21 import bar, converter, harmony, instrument, key, meter, spanner, stream
from music21.musicxml.xmlObjects import MusicXMLWarning

from shm.config import DATA_DIR
from shm.data.loaders.base import PieceLoader
from shm.data.piece import TICKS_PER_BEAT, Piece

# music21 warns about every overfull bar, unknown instrument number and unreadable dynamic in messy scores.
# They do not change the notes we keep, and they bury the progress in the log. Workers import this module too.
warnings.filterwarnings("ignore", category=MusicXMLWarning)

DRUM_CHANNEL = 9


class PdmxLoader(PieceLoader):
    """PDMX: MusicXML scores (.mxl), read with music21.

    Tied notes become one note, and transposing instruments are stored as they sound.
    Drums and chord symbols ("Cmaj7" above the staff) are left out. Repeats are not played twice:
    of the first, second, ... endings only the last one is kept.
    """

    name = "pdmx"

    def __init__(self, subset: str = "rated_deduplicated"):
        """subset: e.g. "rated" or "no_license_conflict". Found in data/subset_paths/<subset>.txt, or else PDMX.csv."""
        super().__init__()
        self.subset = subset

    def paths(self) -> list[Path]:
        listing = DATA_DIR / "subset_paths" / f"{self.subset}.txt"
        if listing.exists():                                          # "./data/1/11/Qm.json" -> "mxl/1/11/Qm.mxl"
            names = [line.replace("./data/", "mxl/").replace(".json", ".mxl") for line in listing.read_text().split()]
            return [DATA_DIR / name for name in names if (DATA_DIR / name).exists()]
        with open(DATA_DIR / "PDMX.csv", newline="", encoding="utf-8") as f:
            paths = [DATA_DIR / row["mxl"] for row in csv.DictReader(f)   # "./mxl/1/11/Qm.mxl"
                     if row["subset:" + self.subset] == "True" and row["mxl"].startswith("./mxl/")]   # "NA" = no file
        return [p for p in paths if p.exists()]

    def read(self, path: Path) -> Piece:
        score = converter.parse(path, forceSource=True, storePickle=False)   # no copy of every file in /tmp
        if not isinstance(score, stream.Score) or not score.parts:
            raise ValueError("no parts")
        score.toSoundingPitch(inPlace=True)
        dropped = find_early_endings(score.parts[0])
        parts = [(part, read_notes(part, dropped)) for part in score.parts if not is_drums(part)]
        parts = [(part, notes) for part, notes in parts if notes]   # empty parts must not use up a number
        if not parts:
            raise ValueError("too few notes")
        rows = [(number, *note) for number, (_, notes) in enumerate(parts) for note in notes]
        part, start, duration, pitch = np.array(rows, dtype=np.int64).T
        return Piece(part, start, duration, pitch,
                     bars=read_bars(score.parts[0], dropped),
                     keys=read_keys(parts[0][0], dropped),
                     instruments=np.array([read_instrument(part) for part, _ in parts], dtype=np.int64))


def to_ticks(beats: float | Fraction) -> int:
    return round(beats * TICKS_PER_BEAT)


def is_drums(part: stream.Part) -> bool:
    flat = part.flatten()
    return (any(i.midiChannel == DRUM_CHANNEL for i in flat.getElementsByClass("Instrument"))
            or bool(flat.getElementsByClass("PercussionClef")))


def find_early_endings(part: stream.Part) -> list[tuple[int, int]]:
    """Where the endings are that are not played the last time through, as (start, end) in ticks.

    An ending is early if a higher one comes right after it. A "1." that ends with a repeat sign is early too,
    because the second ending often has no bracket.
    """
    measures = list(part.getElementsByClass(stream.Measure))
    position = {id(measure): i for i, measure in enumerate(measures)}
    endings = []                                       # (first measure, last measure, number)
    for bracket in part.recurse().getElementsByClass(spanner.RepeatBracket):
        inside = [position[id(m)] for m in bracket.getSpannedElements() if id(m) in position]
        if inside and bracket.numberRange:
            endings.append((min(inside), max(inside), min(bracket.numberRange)))
    number_at = {first: number for first, _, number in endings}

    early = []
    for first, last, number in sorted(endings):
        if last + 1 == len(measures):                  # nothing comes after it, so it is the last one
            continue
        line = measures[last].rightBarline
        repeats = isinstance(line, bar.Repeat) and line.direction == "end"
        if number_at.get(last + 1, 0) > number or (number == 1 and repeats):
            early.append((to_ticks(measures[first].offset), to_ticks(measures[last + 1].offset)))
    return early


def skip_dropped(tick: int, dropped: list[tuple[int, int]]) -> int | None:
    """The new time of `tick` once the dropped stretches are cut out. None if it is inside one."""
    if any(start <= tick < end for start, end in dropped):
        return None
    return tick - sum(end - start for start, end in dropped if end <= tick)


def read_notes(part: stream.Part, dropped: list[tuple[int, int]]) -> list[list[int]]:
    """One part -> list of [start, duration, pitch] in ticks. Tied notes are joined."""
    notes: list[list[int]] = []
    tied: dict[int, list[int]] = {}                    # pitch -> the note waiting for its next half
    for item in part.flatten().notes:                  # every note or chord, in time order
        if isinstance(item, harmony.Harmony):          # a chord symbol, not played
            continue
        start, end = to_ticks(item.offset), to_ticks(float(item.offset) + float(item.quarterLength))
        duration = end - start
        start = skip_dropped(start, dropped)
        if start is None:
            continue
        for n in getattr(item, "notes", [item]):       # a chord has several notes
            if not hasattr(n, "pitch"):                # a drum hit
                continue
            tie = n.tie.type if n.tie else None
            first_half = tied.pop(n.pitch.midi, None) if tie in ("continue", "stop") else None
            if first_half is not None and abs(first_half[0] + first_half[1] - start) <= 1:   # 1 tick: rounding
                note = first_half
                note[1] = start + duration - note[0]   # make the first half longer
            else:
                note = [start, duration, n.pitch.midi]
                notes.append(note)
            if tie in ("start", "continue"):
                tied[n.pitch.midi] = note
    return notes


def read_bars(part: stream.Part, dropped: list[tuple[int, int]]) -> np.ndarray:
    """The bars of one part, as in Piece.bars."""
    bars = []
    signature = None
    for measure in part.getElementsByClass(stream.Measure):
        signature = measure.timeSignature or signature
        if not isinstance(signature, meter.TimeSignature):   # none yet, or "senza misura" (free time)
            raise ValueError("no time signature")
        start = skip_dropped(to_ticks(measure.offset), dropped)
        if start is not None:
            bars.append((start, signature.numerator, signature.denominator))
    if not bars:
        raise ValueError("no bars")
    return np.array(bars, dtype=np.int64)


def read_keys(part: stream.Part, dropped: list[tuple[int, int]]) -> np.ndarray:
    """The key changes of one part, as in Piece.keys."""
    keys = []
    for signature in part.flatten().getElementsByClass(key.KeySignature):
        start = skip_dropped(to_ticks(signature.offset), dropped)
        if start is None or signature.sharps is None or (keys and keys[-1][1] == signature.sharps):
            continue                                   # in a dropped ending, not a normal key, or no change
        mode = signature.mode if isinstance(signature, key.Key) else None   # many scores do not say major or minor
        keys.append((start, signature.sharps, {"major": 0, "minor": 1}.get(mode, -1)))
    return np.array(keys, dtype=np.int64).reshape(-1, 3)


def read_instrument(part: stream.Part) -> int:
    """The MIDI program of one part: from the file, or else guessed from the part name. -1 if unknown."""
    for found in part.flatten().getElementsByClass(instrument.Instrument):
        if found.midiProgram is not None:
            return found.midiProgram
    try:
        program = instrument.fromString(part.partName or "").midiProgram
    except instrument.InstrumentException:             # a name music21 does not know
        return -1
    return -1 if program is None else program
