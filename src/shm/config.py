"""All the numbers we may want to change live here."""
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"   # <repo>/data

# --- music grid ---
SLOTS_PER_BEAT = 4                  # a beat is cut into 4 slots (16th notes)
SLOTS_PER_BAR = 4 * SLOTS_PER_BEAT  # we only support 4/4 -> 16 slots per bar
MAX_PARTS = 4                       # at most 4 instruments
MAX_BARS = 16                       # only the first 16 bars of each piece
MAX_DUR = 32                        # longest note = 32 slots (2 bars)

# --- sequence ---
SEQ_LEN = 256                       # rows per training example (1 start row + up to 255 notes)

# --- model (small on purpose) ---
D_MODEL = 128
N_HEADS = 4
N_LAYERS = 4
DROPOUT = 0.1

# --- data ---
MIN_NOTES = 16                      # how many notes does a piece minimally have to have

# --- training ---
BATCH_SIZE = 32
EPOCHS = 10
LR = 3e-4
MAX_FILES = 2000                    # how many .mxl files to load (raise later)
SUBSET = "rated_deduplicated"       # which PDMX subset to train on (a "subset:..." column in PDMX.csv)
