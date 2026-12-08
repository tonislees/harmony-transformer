import json
import tomllib
from dataclasses import MISSING, asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Self

from shm.data.piece import TICKS_PER_BEAT

DATA_DIR = Path(__file__).resolve().parents[2] / "data"         # <repo>/data
CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"   # <repo>/configs, one .toml file per experiment


@dataclass(frozen=True)
class Config:
    """Everything you can change in an experiment. The values here are the defaults for new runs.

    An experiment is a file with only what differs: configs/medium.toml, python -m shm.train --config medium
    For a quick test, use the command line:         python -m shm.train --run test epochs=1
    or code:                                        Config(d_model=256, n_layers=8)
    Every run saves its own copy in data/runs/<name>/config.json.
    """

    # --- music: what fits in one training example ---
    slots_per_beat: int = 4      # the time grid: a beat is cut into 4 slots (16th notes)
    max_parts: int = 4           # how many instruments, pieces with more are not used
    max_bars: int = 16           # pieces are cut into segments of this many bars
    max_dur: int = 32            # the longest note, in slots (32 = 2 bars of 4/4)

    # --- segments: which ones are good enough to train on ---
    min_bars: int = 8            # drop leftovers shorter than this
    min_notes: int = 16          # drop segments with fewer notes
    max_off_grid: float = 0.05   # drop segments where a larger share of the notes starts off the grid (triplets)
    time_signatures: tuple[tuple[int, int], ...] = ((4, 4),)   # cut around bars with any other. 2/2 counts as 4/4
    to_c: bool = True            # move every segment to C major / A minor

    # --- tokenizer ---
    tokenizer: str = "note_row"  # our own format, or the name of a MidiTok format, e.g., REMI
    tokenizer_settings: dict = field(default_factory=dict)   # extra MidiTok options, {"base_tokenizer": "REMI"} for MMM

    # --- model (small on purpose) ---
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    dropout: float = 0.1
    seq_len: int = 512           # the most rows in a sequence. Fits 98% of the note_row segments, REMI needs about 1536

    # --- training: the only ones you can still change when you resume a run ---
    epochs: int = 10             # in total, the ones from before a resume included
    batch_size: int = 32
    lr: float = 3e-4             # highest learning rate: climbs to this, then drops to 10% of it by the last epoch
    warmup_steps: int = 100      # how many batches the climb takes, but never more than 10% of the run

    def __post_init__(self):
        # .json files have lists, not tuples
        object.__setattr__(self, "time_signatures", tuple((n, d) for n, d in self.time_signatures))
        for name in ("slots_per_beat", "max_parts", "max_bars", "max_dur", "d_model", "n_heads", "n_layers", "seq_len",
                     "epochs", "batch_size"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1, got {getattr(self, name)}")
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps cannot be negative, got {self.warmup_steps}")
        if TICKS_PER_BEAT % self.slots_per_beat:
            raise ValueError(f"slots_per_beat must divide {TICKS_PER_BEAT}, got {self.slots_per_beat}")
        if self.min_bars > self.max_bars:
            raise ValueError(f"min_bars ({self.min_bars}) is more than max_bars ({self.max_bars})")
        if self.d_model % self.n_heads:
            raise ValueError(f"n_heads ({self.n_heads}) must divide d_model ({self.d_model})")

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: Path) -> Self:
        return cls(**json.loads(Path(path).read_text()))

    def change(self, changes: list[str]) -> Self:
        """A copy with some settings changed, written as on the command line: ["d_model=256", "to_c=false"]."""
        new = {}
        for change in changes:
            name, equals, text = change.partition("=")
            if not equals:
                raise ValueError(f"write changes as name=value, got {change!r}")
            if name not in asdict(self):
                raise ValueError(f"unknown setting {name!r}, choose from: {', '.join(asdict(self))}")
            new[name] = parse_like(getattr(self, name), name, text)
        return replace(self, **new)

    def show(self) -> str:
        """All settings as text, one per line. The ones that are not the default are marked."""
        lines = []
        for f in fields(self):
            value = getattr(self, f.name)
            default = f.default if f.default_factory is MISSING else f.default_factory()
            lines.append(f"{f.name:20}{value}" + ("" if value == default else f"     <- default: {default}"))
        return "\n".join(lines)


def read_changes(path: Path) -> list[str]:
    """A .toml file -> the changes in it, as Config.change wants them: ["d_model=256", "epochs=30"]."""
    settings = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    return [f"{name}={value if isinstance(value, str) else json.dumps(value)}" for name, value in settings.items()]


def parse_like(old, name: str, text: str):
    """Text -> a value of the same type as the old one."""
    try:
        if isinstance(old, str):
            return text
        if isinstance(old, bool):                              # before int, because True is an int too
            return {"true": True, "false": False}[text.lower()]
        if isinstance(old, (int, float)):
            return type(old)(text)
        value = json.loads(text)
        if isinstance(old, dict):                              # {"base_tokenizer": "REMI"}
            return dict(value)
        return tuple((n, d) for n, d in value)                 # [[4, 4], [3, 4]]
    except (ValueError, KeyError, TypeError):
        raise ValueError(f"{name} cannot be {text!r}, it should look like {json.dumps(old)}") from None
