"""Read the downloaded PDMX scores and save them as a PieceStore in data/pieces/pdmx, which training reads.
Usage:  python scripts/build_pieces.py                                 <- all downloaded scores of rated_deduplicated
        python scripts/build_pieces.py --subset rated --max-files 100
Delete data/pieces/pdmx first to build it again, e.g. after downloading more scores.
"""
import argparse
import os

from shm.config import DATA_DIR
from shm.data.loaders.pdmx import PdmxLoader


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subset", default="rated_deduplicated")
    parser.add_argument("--max-files", type=int, help="default: all")
    parser.add_argument("--workers", type=int, default=max(1, (os.process_cpu_count() or 1) - 1),
                        help="how many scores to read at the same time, default: %(default)s")
    args = parser.parse_args()
    folder = DATA_DIR / "pieces/pdmx"
    if folder.exists():
        parser.error(f"{folder} already exists, delete it first to build it again")
    store = PdmxLoader(args.subset).save(folder, args.max_files, args.workers)
    print(f"{len(store)} pieces saved in {folder}, skipped files: {store.skipped}")


if __name__ == "__main__":     # needed for more than one worker
    main()
