"""Step 4: load many files, tokenize them, stack into one big tensor (cached on disk)."""
from glob import glob
import torch
from tqdm import tqdm
from .config import DATA_DIR, MAX_FILES
from .data import load_notes
from .tokenizer import encode


def get_data(max_files=MAX_FILES):
    """Returns a LongTensor of shape (num_pieces, SEQ_LEN, 5)."""
    cache = DATA_DIR / f"cache_{max_files}.pt"
    if cache.exists():
        return torch.load(cache)
    paths = sorted(glob(str(DATA_DIR / "mxl" / "**" / "*.mxl"), recursive=True))[:max_files]
    pieces = []
    for p in tqdm(paths, desc="reading scores"):
        try:
            notes = load_notes(p)
        except Exception:                                 # some files are broken: just skip them
            continue
        if len(notes) >= 16:                              # skip nearly-empty pieces
            pieces.append(torch.tensor(encode(notes)))
    data = torch.stack(pieces)
    torch.save(data, cache)
    return data
