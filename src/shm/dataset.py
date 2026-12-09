"""Step 4: load many files, tokenize them, split into train / held-out, stack into tensors (cached on disk).

Run  python -m shm.dataset  to build the cache and print how many files survive each filter.
"""
import csv
import zlib
from collections import Counter
import torch
from tqdm import tqdm
from .config import DATA_DIR, MAX_FILES, SUBSET, SOURCE, HELD_OUT_EVERY
from .data import load_notes, Skip
from .tokenizer import encode, fit_notes

MIN_NOTES = 16


def subset_files(subset=SUBSET):
    """Paths of the .mxl files in one PDMX subset (PDMX.csv has a True/False column per subset)."""
    with open(DATA_DIR / "PDMX.csv", newline="", encoding="utf-8") as f:
        return [DATA_DIR / row["mxl"][2:]                      # "./mxl/1/11/Qm.mxl" -> data/mxl/1/11/Qm.mxl
                for row in csv.DictReader(f)
                if row["subset:" + subset] == "True" and row["mxl"].startswith("./mxl/")]   # skip rows with no file ("NA")


def source_files(source=SOURCE):
    if source == "bach":
        from music21 import corpus
        return list(corpus.getComposer("bach"))
    return [p for p in subset_files() if p.exists()]           # only files we have unpacked


def is_held_out(path):
    """Same answer on every machine: depends only on the file name."""
    return zlib.crc32(path.name.encode()) % HELD_OUT_EVERY == 0


def get_data(source=SOURCE, max_files=MAX_FILES):
    """Returns {"train": LongTensor (n, SEQ_LEN, 5), "held": LongTensor (m, SEQ_LEN, 5), "counts": dict}."""
    name = SUBSET if source == "pdmx" else source
    cache = DATA_DIR / f"cache_{name}_{max_files}.pt"
    if cache.exists():
        return torch.load(cache)
    paths = source_files(source)[:max_files]
    counts = Counter({"files": len(paths)})
    split = {"train": [], "held": []}
    for p in tqdm(paths, desc="reading scores"):
        try:
            notes = load_notes(p)
        except Skip as e:
            counts["skip: " + str(e)] += 1
            continue
        except Exception:
            counts["skip: could not parse"] += 1
            continue
        kept, cut = fit_notes(notes)
        if len(kept) < MIN_NOTES:
            counts["skip: fewer than 16 notes"] += 1
            continue
        counts["kept"] += 1
        counts["cut to fit SEQ_LEN"] += cut
        split["held" if is_held_out(p) else "train"].append(torch.tensor(encode(notes)))
    data = {k: torch.stack(v) for k, v in split.items()}
    data["counts"] = dict(counts)
    DATA_DIR.mkdir(exist_ok=True)
    torch.save(data, cache)
    return data


if __name__ == "__main__":
    d = get_data()
    for k, v in d["counts"].items():
        print(f"{k:28s} {v}")
    print(f"{'train pieces':28s} {len(d['train'])}\n{'held-out pieces':28s} {len(d['held'])}")
