"""Step 4: load many files, tokenize them, stack into one big tensor (cached on disk)."""
import csv
import torch
from tqdm import tqdm
from shm.config import DATA_DIR, MAX_FILES, SUBSET
from shm.data.old_notes import load_notes
from shm.tokenizers.base import encode


def subset_files(subset=SUBSET):
    """Paths of the .mxl files in one PDMX subset (PDMX.csv has a True/False column per subset)."""
    with open(DATA_DIR / "PDMX.csv", newline="", encoding="utf-8") as f:
        return [DATA_DIR / row["mxl"][2:]                      # "./mxl/1/11/Qm.mxl" -> data/mxl/1/11/Qm.mxl
                for row in csv.DictReader(f)
                if row["subset:" + subset] == "True" and row["mxl"].startswith("./mxl/")]   # skip rows with no file ("NA")


def get_data(max_files=MAX_FILES):
    """Returns a LongTensor of shape (num_pieces, SEQ_LEN, 5)."""
    cache = DATA_DIR / f"cache_{SUBSET}_{max_files}.pt"
    if cache.exists():
        return torch.load(cache)
    paths = [p for p in subset_files() if p.exists()][:max_files]   # only files we have unpacked
    print(f"{len(paths)} files found for subset '{SUBSET}'")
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
