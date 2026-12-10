"""Print the numbers for the Data paragraph of the report: scores read and rejected, bars lost and why, examples per split.

    python scripts/data_stats.py                 (uses the settings and tokenizer of data/runs/medium)
    python scripts/data_stats.py --run remi
"""
import argparse
import json
from collections import Counter

from shm.config import DATA_DIR, Config
from shm.data.dataset import SegmentDataset
from shm.data.piece_store import PieceStore
from shm.data.split import split_pieces
from shm.tokenizers.factory import load_tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="medium", help="name of the run, a folder in data/runs")
    args = parser.parse_args()

    folder = DATA_DIR / "runs" / args.run
    config = Config.load(folder / "config.json")
    tok = load_tokenizer(folder / "tokenizer.json")
    store_folder = DATA_DIR / "pieces/pdmx"
    store = PieceStore(store_folder)

    rejected = json.loads((store_folder / "info.json").read_text())["skipped"]   # scores build_pieces could not use
    print(f"scores read: {len(store)}, rejected: {sum(rejected.values())}")
    for reason, n in sorted(rejected.items(), key=lambda item: -item[1]):
        print(f"    {n:7}  {reason}")

    total_bars = sum(len(store[i].bars) for i in range(len(store)))
    lost = Counter()                      # bars dropped while cutting and tokenizing, {reason: bars}
    for split in ("train", "validation", "test"):
        data = SegmentDataset(split_pieces(store, split), tok, config)
        lost += data.skipped
        print(f"{split:10} excerpts: {len(data):7}   notes: {data.notes}")

    lost_bars = sum(lost.values())
    print(f"\nbars read: {total_bars}, kept: {total_bars - lost_bars} ({1 - lost_bars / total_bars:.0%})")
    for reason, n in lost.most_common():
        print(f"    {n:8}  {n / total_bars:5.1%}  {reason}")


if __name__ == "__main__":
    main()
