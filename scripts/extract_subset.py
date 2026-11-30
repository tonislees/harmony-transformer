"""Unpack only the scores of one PDMX subset from data/mxl.tar.gz (much faster than unpacking all 254K files).
Usage:  python scripts/extract_subset.py rated_deduplicated
The subset names are the "subset:..." columns of data/PDMX.csv.
"""
import csv, sys, tarfile
from pathlib import Path

subset = sys.argv[1] if len(sys.argv) > 1 else "rated_deduplicated"
data = Path("data")

# 1. which files do we want? (the CSV has one True/False column per subset)
wanted = set()
with open(data / "PDMX.csv", newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if row["subset:" + subset] == "True" and row["mxl"].startswith("./mxl/"):   # a few rows have no file ("NA")
            wanted.add(row["mxl"][2:])          # "./mxl/1/11/Qm.mxl" -> "mxl/1/11/Qm.mxl"
print(f"{len(wanted)} files in subset '{subset}'")

# 2. read the archive once from start to end and keep only those files
done = 0
with tarfile.open(data / "mxl.tar.gz", "r|gz") as tar:
    for member in tar:
        if member.name in wanted:
            tar.extract(member, data)
            done += 1
            if done % 1000 == 0:
                print(done, "extracted")
print(f"done: {done} of {len(wanted)} extracted")
