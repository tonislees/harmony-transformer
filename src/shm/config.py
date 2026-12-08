"""What several modules share. Settings of one module live next to its code."""
from dataclasses import dataclass
from pathlib import Path

from shm.data.piece import TICKS_PER_BEAT

DATA_DIR = Path(__file__).resolve().parents[2] / "data"   # <repo>/data


@dataclass(frozen=True)
class MusicConfig:
    """What fits in one training example. Segments and tokenizers must get the same one, or notes get lost."""
    slots_per_beat: int = 4   # the time grid: a beat is cut into 4 slots (16th notes)
    max_parts: int = 4        # how many instruments
    max_bars: int = 16        # how many bars
    max_dur: int = 32         # the longest note, in slots (32 = 2 bars of 4/4)

    def __post_init__(self):
        if min(self.slots_per_beat, self.max_parts, self.max_bars, self.max_dur) < 1:
            raise ValueError(f"all settings must be at least 1, got {self}")
        if TICKS_PER_BEAT % self.slots_per_beat:
            raise ValueError(f"slots_per_beat must divide {TICKS_PER_BEAT}, got {self.slots_per_beat}")


# --- sequence ---
SEQ_LEN = 256                       # rows per training example (1 start row + up to 255 notes)

# --- model (small on purpose) ---
D_MODEL = 128
N_HEADS = 4
N_LAYERS = 4
DROPOUT = 0.1

# --- training ---
BATCH_SIZE = 32
EPOCHS = 10
LR = 3e-4
