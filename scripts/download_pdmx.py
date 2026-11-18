"""Resumable PDMX downloader (Zenodo record 15571083).
Usage:  python scripts/download_pdmx.py csv mid      <- only files whose name contains these words
        python scripts/download_pdmx.py              <- everything (huge!)
If the connection drops it waits 10 s and continues where it stopped.
"""
import sys, time, requests
from pathlib import Path
from tqdm import tqdm

OUT = Path("data")
OUT.mkdir(exist_ok=True)
files = requests.get("https://zenodo.org/api/records/15571083", timeout=30).json()["files"]
words = sys.argv[1:]

for f in files:
    name, size, url = f["key"], f["size"], f["links"]["self"]
    if words and not any(w in name for w in words):
        continue
    dest = OUT / name
    while True:
        have = dest.stat().st_size if dest.exists() else 0
        if have >= size:
            break
        try:
            r = requests.get(url, headers={"Range": f"bytes={have}-"}, stream=True, timeout=(30, 120))
            r.raise_for_status()
            if r.status_code != 206:                       # server ignored Range: start over
                have = 0
            with open(dest, "ab" if have else "wb") as out, tqdm(total=size, initial=have, unit="B", unit_scale=True, desc=name) as bar:
                for chunk in r.iter_content(1 << 20):
                    out.write(chunk)
                    bar.update(len(chunk))
        except requests.RequestException as e:
            print("connection problem, retrying in 10 s:", e)
            time.sleep(10)
