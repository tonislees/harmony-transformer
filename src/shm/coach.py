import json
import math
import time
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from shm.config import Config
from shm.data.dataset import SegmentDataset, make_batch
from shm.model import SHM
from shm.tokenizers.base import SymMusicTokenizer


class Coach:
    """Trains a model and keeps the run in a folder, so that it can stop and continue later:

        coach = Coach(model, tok, train_data, validation_data, folder, config)
        coach.resume()      # only to continue a stopped run
        coach.fit()

    The learning rate climbs at the start and then slowly drops until config.epochs, see learning_rate.
    The folder gets:
        config.json      all settings
        history.json     losses and times per epoch, for plots (pd.read_json)
        model.pt         the weights with the best validation loss, for generating music
        tokenizer.json   the tokenizer the model was trained with, it does not work with another one
        checkpoint.pt    everything after the last finished epoch, for resume
    """

    def __init__(self, model: SHM, tok: SymMusicTokenizer, train_data: SegmentDataset, validation_data: SegmentDataset,
                 folder: Path, config: Config):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device)
        self.tok = tok
        self.folder = Path(folder)
        self.config = config
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=config.lr)
        collate = partial(make_batch, pad_row=tok.pad_row)
        self.train_loader = DataLoader(train_data, config.batch_size, shuffle=True, collate_fn=collate)
        self.validation_loader = DataLoader(validation_data, config.batch_size, collate_fn=collate)
        self.step = 0                   # how many batches the run has trained on
        self.history: list[dict] = []   # one dict per finished epoch, see fit

    @property
    def best_loss(self) -> float:
        """The lowest validation loss so far."""
        return min((epoch["validation_loss"] for epoch in self.history), default=float("inf"))

    def fit(self, epochs: int | None = None) -> None:
        """Train until the run has config.epochs epochs in total, the ones from before a resume included.

        epochs: stop earlier, after this many. The learning rate still follows the plan for config.epochs.
        """
        epochs = self.config.epochs if epochs is None else epochs
        if not self.history and self.checkpoint_path.exists():
            raise FileExistsError(f"{self.folder} already has a run: resume it, delete it, or use another folder")
        while len(self.history) < epochs:
            began = time.perf_counter()
            train_loss, batch_losses = self.train_epoch()
            validation_loss = self.validate()
            is_best = validation_loss < self.best_loss
            self.history.append({
                "epoch": len(self.history) + 1,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "lr": self.opt.param_groups[0]["lr"],        # at the end of the epoch
                "batch_size": self.config.batch_size,        # can change when a run is resumed
                "seconds": round(time.perf_counter() - began, 1),
                "batch_losses": batch_losses,                # the train loss of every batch, for a detailed curve
            })
            self.save(is_best)
            print(f"epoch {len(self.history)}/{epochs}: train loss {train_loss:.3f}, "
                  f"validation loss {validation_loss:.3f}{' (best)' if is_best else ''}")

    def train_epoch(self) -> tuple[float, list[float]]:
        """Train on all the training data once. Returns the average loss per row, and the loss of every batch."""
        self.model.train()
        self.step = len(self.history) * len(self.train_loader)
        return self.go_through(self.train_loader, "training", self.train_step)

    @torch.no_grad()
    def validate(self) -> float:
        """The average loss per row on the validation data. Does not change the model."""
        self.model.eval()                                    # no dropout
        return self.go_through(self.validation_loader, "validation", self.model.loss)[0]

    def train_step(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        for group in self.opt.param_groups:
            group["lr"] = learning_rate(self.step, self.config.epochs * len(self.train_loader), self.config)
        loss = self.model.loss(x, y)
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)   # one odd batch cannot ruin the model
        self.opt.step()
        self.step += 1
        return loss

    def go_through(self, loader: DataLoader, name: str, step) -> tuple[float, list[float]]:
        """Call step(x, y) -> loss on every batch, with a progress bar. Returns the same as train_epoch."""
        total = rows = 0
        batch_losses = []
        bar = tqdm(loader, desc=name, leave=False)
        for batch in bar:
            batch = batch.to(self.device)
            x, y = batch[:, :-1], batch[:, 1:]               # predict each next row from the rows before it
            loss = step(x, y).item()
            n = (y[..., 0] != self.tok.pad_row[0]).sum().item()   # batches have different numbers of real rows
            batch_losses.append(round(loss, 4))
            total += loss * n
            rows += n
            bar.set_postfix(loss=f"{total / rows:.3f}")
        return total / rows, batch_losses

    @property
    def checkpoint_path(self) -> Path:
        return self.folder / "checkpoint.pt"

    def save(self, is_best: bool) -> None:
        """Write the checkpoint, and model.pt too if this is the best model so far."""
        self.folder.mkdir(parents=True, exist_ok=True)
        self.config.save(self.folder / "config.json")
        self.tok.save(self.folder / "tokenizer.json")
        if is_best:
            save_safely(self.model.state_dict(), self.folder / "model.pt")
        (self.folder / "history.json").write_text(json.dumps(self.history))
        save_safely({"model": self.model.state_dict(), "opt": self.opt.state_dict(), "history": self.history},
                    self.checkpoint_path)

    def resume(self) -> None:
        """Continue after the last finished epoch. The learning rate follows the config of this Coach."""
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model"])
        self.opt.load_state_dict(checkpoint["opt"])
        self.history = checkpoint["history"]


def learning_rate(step: int, total_steps: int, config: Config) -> float:
    """Warm-up, then cosine decay: climbs in a straight line to config.lr, then drops in a smooth curve to 10% of it."""
    warmup = min(config.warmup_steps, total_steps // 10)
    if step < warmup:
        return config.lr * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))   # 0 = warm-up done, 1 = end of the run
    return config.lr * (0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2)


def save_safely(state: dict, path: Path) -> None:
    """Write to "<path>.partial" first, so that being stopped halfway does not ruin the old file."""
    partial_path = path.with_name(path.name + ".partial")
    torch.save(state, partial_path)
    partial_path.replace(path)
