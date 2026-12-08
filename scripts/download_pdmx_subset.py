"""Download only some scores of one PDMX subset into data/mxl/. Needs no other files (no PDMX.csv, no big archives).
Usage:  python scripts/download_pdmx_subset.py                          <- 500 scores of rated_deduplicated
        python scripts/download_pdmx_subset.py --max-files 2000         <- scores you already have are kept and counted
        python scripts/download_pdmx_subset.py --max-files 0            <- the whole subset (reads up to 1.9 GB)
        python scripts/download_pdmx_subset.py --subset no_license_conflict
The archive is read as a stream and never saved: we keep the scores we want and stop when we have enough.
"""
import argparse
import tarfile
import time
from pathlib import Path

import requests
from tqdm import tqdm
from urllib3.exceptions import HTTPError

URL = "https://zenodo.org/api/records/15571083/files/{}/content"
DATA = Path(__file__).resolve().parents[1] / "data"
SUBSETS = ["rated_deduplicated", "rated", "deduplicated", "no_license_conflict", "all_valid", "all"]
MAX_RETRIES = 10   # in a row, without getting any new data


class WebFile:
    """A file on the web that tarfile can read from start to end. Continues where it was if the connection drops."""

    def __init__(self, name: str):
        self.url = URL.format(name)
        self.position = 0
        self.response = None
        self.bar = tqdm(desc=f"reading {name}", unit="B", unit_scale=True)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.disconnect()
        self.bar.close()

    def connect(self) -> None:
        self.response = requests.get(self.url, headers={"Range": f"bytes={self.position}-"}, stream=True,
                                     timeout=(30, 120))
        self.response.raise_for_status()
        if self.position and self.response.status_code != 206:
            raise requests.RequestException("the server cannot continue halfway")
        if self.bar.total is None:
            self.bar.total = int(self.response.headers["Content-Length"])

    def disconnect(self) -> None:
        if self.response is not None:
            self.response.close()
        self.response = None

    def read(self, size: int) -> bytes:
        for attempt in range(MAX_RETRIES):
            try:
                if self.response is None:
                    self.connect()
                data = self.response.raw.read(size)
                if data or self.position >= self.bar.total:
                    self.position += len(data)
                    self.bar.update(len(data))
                    return data
                problem = "the connection was closed too early"
            except (requests.RequestException, OSError, HTTPError) as error:
                problem = error
            self.disconnect()
            tqdm.write(f"connection problem, retrying in 10 s: {problem}")
            time.sleep(10)
        raise SystemExit("giving up, run the script again later")


def download(archive: str, wanted: set[str], max_files: int) -> int:
    """Save the wanted files of a .tar.gz on Zenodo in data/, until max_files of them are there. Returns how many are."""
    have = sum((DATA / name).exists() for name in wanted)
    if have >= max_files:
        return have
    with WebFile(archive) as web, tarfile.open(fileobj=web, mode="r|gz") as tar:
        for member in tar:
            path = DATA / member.name
            if member.name not in wanted or path.exists():
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(path.name + ".partial")   # so a run stopped halfway leaves no half score
            partial.write_bytes(tar.extractfile(member).read())
            partial.rename(path)
            have += 1
            web.bar.set_postfix(files=have)
            if have >= max_files:
                break
    return have


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subset", choices=SUBSETS, default=SUBSETS[0])
    parser.add_argument("--max-files", type=int, default=500, help="how many scores to have in the end, 0 = all")
    args = parser.parse_args()
    if args.max_files < 0:
        parser.error("--max-files cannot be negative")

    listing = f"subset_paths/{args.subset}.txt"                  # the loader reads this file too
    download("subset_paths.tar.gz", {listing}, 1)
    lines = (DATA / listing).read_text().split()                 # "./data/1/11/Qm.json" -> "mxl/1/11/Qm.mxl"
    wanted = {line.replace("./data/", "mxl/").replace(".json", ".mxl") for line in lines}
    have = download("mxl.tar.gz", wanted, args.max_files or len(wanted))
    print(f"{have} of the {len(wanted)} scores in '{args.subset}' are in {DATA / 'mxl'}")


if __name__ == "__main__":
    main()
