"""Step 7: write a new piece.  Run:  python -m shm.generate   (makes output/sample.musicxml)
      python -m shm.generate --run big --temperature 0.9      (another run from data/runs, safer choices)
"""
import argparse
from pathlib import Path

from shm.composer import Composer, write_musicxml
from shm.config import DATA_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="default", help="name of the run, a folder in data/runs")
    parser.add_argument("--temperature", type=float, default=1.0, help="below 1 = safer, above 1 = wilder")
    args = parser.parse_args()
    piece = Composer.load(DATA_DIR / "runs" / args.run).compose(args.temperature)
    Path("output").mkdir(exist_ok=True)
    write_musicxml(piece, "output/sample.musicxml")
    print("wrote output/sample.musicxml with", len(piece.pitch), "notes")


if __name__ == "__main__":
    main()
