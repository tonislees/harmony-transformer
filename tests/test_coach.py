import numpy as np
import pandas as pd
import pytest
import torch

from shm.coach import Coach, learning_rate
from shm.config import Config
from shm.data.dataset import SegmentDataset
from shm.data.piece import Piece, make_bars
from shm.model import SHM
from shm.tokenizers.note_row import NoteRowTokenizer


def make_coach(folder, batch_size=2, lr=1e-3, epochs=3):
    start = np.arange(24 * 4) * 480                               # 24 bars -> a segment of 16 bars and one of 8
    piece = Piece(part=start * 0, start=start, duration=start * 0 + 480, pitch=60 + np.arange(len(start)) % 5,
                  bars=make_bars(24 * 1920))
    config = Config(batch_size=batch_size, lr=lr, epochs=epochs)
    tok = NoteRowTokenizer(config)
    data = SegmentDataset([piece], tok, config)
    return Coach(SHM(tok.vocab_sizes, tok.pad_row, config), tok, data, data, folder, config)


def test_fit_learns_and_saves(tmp_path):
    coach = make_coach(tmp_path / "run")
    before = coach.validate()
    coach.fit()
    assert len(coach.history) == 3 and coach.best_loss < before
    assert {p.name for p in coach.folder.iterdir()} == {"model.pt", "tokenizer.json", "checkpoint.pt", "config.json",
                                                        "history.json"}
    history = pd.read_json(coach.folder / "history.json")
    assert history["epoch"].tolist() == [1, 2, 3]
    assert history["validation_loss"].min() == pytest.approx(coach.best_loss)
    assert history["batch_losses"].map(len).tolist() == [1, 1, 1]   # 2 segments = 1 batch
    assert Config.load(coach.folder / "config.json") == coach.config


def test_validate_does_not_depend_on_batch_size(tmp_path):
    one, two = make_coach(tmp_path, batch_size=1), make_coach(tmp_path, batch_size=2)
    two.model.load_state_dict(one.model.state_dict())
    assert one.validate() == pytest.approx(two.validate(), abs=1e-4)


def test_resumed_run_is_the_same_as_one_that_never_stopped(tmp_path):
    coach = make_coach(tmp_path)
    coach.fit(epochs=2)
    again = make_coach(tmp_path)
    again.resume()
    for c in (coach, again):
        torch.manual_seed(0)                                      # the same shuffling and dropout
        c.fit()
    assert len(again.history) == 3
    assert again.history[:2] == coach.history[:2]
    for name in ("train_loss", "validation_loss", "lr"):
        assert again.history[2][name] == pytest.approx(coach.history[2][name], abs=1e-4)


def test_resume_uses_the_new_learning_rate(tmp_path):
    make_coach(tmp_path).fit(epochs=1)
    again = make_coach(tmp_path, lr=1e-5)
    again.resume()
    again.fit(epochs=2)
    assert again.history[0]["lr"] == 1e-3                         # 3 batches in total: too short for a warm-up
    assert again.history[1]["lr"] == pytest.approx(learning_rate(1, 3, again.config)) and again.history[1]["lr"] < 1e-5


def test_learning_rate():
    config = Config(lr=1.0, warmup_steps=100)
    rates = [learning_rate(step, 2000, config) for step in range(2001)]
    assert rates[0] == 0.01 and rates[99] == 1.0 and rates[100] == 1.0
    assert rates[:100] == sorted(rates[:100]) and rates[100:] == sorted(rates[100:], reverse=True)
    assert rates[1050] == pytest.approx(0.55)                     # halfway the decay
    assert rates[2000] == pytest.approx(0.1) and learning_rate(5000, 2000, config) == pytest.approx(0.1)
    assert learning_rate(19, 200, config) == 1.0                  # a short run: the warm-up is 10% = 20 batches
    assert learning_rate(0, 5, config) == 1.0                     # a very short one has none


def test_model_file_keeps_the_best_weights(tmp_path):
    coach = make_coach(tmp_path)
    coach.fit(epochs=1)
    best = (tmp_path / "model.pt").read_bytes()
    coach.history[0]["validation_loss"] = 0.0                          # nothing can be better than this
    coach.fit(epochs=2)
    assert (tmp_path / "model.pt").read_bytes() == best


def test_new_run_does_not_overwrite_an_old_one(tmp_path):
    make_coach(tmp_path).fit(epochs=1)
    with pytest.raises(FileExistsError):
        make_coach(tmp_path).fit(epochs=1)
