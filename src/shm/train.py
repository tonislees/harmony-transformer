"""Train a model. Needs the pieces in data/pieces/pdmx (scripts/build_pieces.py).
Run:  python -m shm.train --config medium              the settings in configs/medium.toml, saved in data/runs/medium
      python -m shm.train --config medium --resume     continue that run
      python -m shm.train --run test epochs=1          a quick test: the defaults in config.py, with some changes
      python -m shm.train --config medium --show       only print the settings
"""
import argparse
from dataclasses import replace

from shm.coach import Coach
from shm.config import CONFIGS_DIR, DATA_DIR, Config, read_changes
from shm.data.dataset import SegmentDataset
from shm.data.piece_store import PieceStore
from shm.data.split import split_pieces
from shm.model import SHM
from shm.tokenizers.factory import load_tokenizer, make_tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("changes", nargs="*", metavar="name=value", help="settings to change, see Config in config.py")
    parser.add_argument("--config", help="name of a file in configs/, without .toml")
    parser.add_argument("--run", help="name of the run, a folder in data/runs. Default: the same as --config")
    parser.add_argument("--resume", action="store_true", help="continue the run, with the settings it was started with")
    parser.add_argument("--show", action="store_true", help="print the settings and stop")
    args = parser.parse_intermixed_args()
    folder = DATA_DIR / "runs" / (args.run or args.config or "default")
    has_run = (folder / "checkpoint.pt").exists()
    if args.resume and not has_run:
        parser.error(f"{folder} has no run to resume")
    if has_run and not args.resume and not args.show:
        parser.error(f"{folder} already has a run: add --resume, pick another --run name, or delete it")

    try:
        old = Config.load(folder / "config.json") if args.resume else Config()
        from_file = read_changes(CONFIGS_DIR / f"{args.config}.toml") if args.config else []
        config = old.change(from_file + args.changes)        # the command line wins
        if args.resume and replace(
                config, epochs=old.epochs, batch_size=old.batch_size, lr=old.lr, warmup_steps=old.warmup_steps) != old:
            raise ValueError("when you resume, you can only change epochs, batch_size, lr and warmup_steps")
        tok = load_tokenizer(folder / "tokenizer.json") if args.resume else make_tokenizer(config)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    print(config.show())
    if args.show:
        return

    store = PieceStore(DATA_DIR / "pieces/pdmx")
    train_data = SegmentDataset(split_pieces(store, "train"), tok, config)
    validation_data = SegmentDataset(split_pieces(store, "validation"), tok, config)
    model = SHM(tok.vocab_sizes, tok.pad_row, config)
    coach = Coach(model, tok, train_data, validation_data, folder, config)
    if args.resume:
        coach.resume()
    print(f"segments: {len(train_data)} train, {len(validation_data)} validation   device: {coach.device}   "
          f"parameters: {sum(p.numel() for p in model.parameters())}   epochs done: {len(coach.history)}")
    coach.fit()


if __name__ == "__main__":
    main()
