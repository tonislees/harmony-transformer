import numpy as np
import pytest

from shm.config import MusicConfig
from shm.data.dataset import SegmentDataset, make_batch
from shm.data.piece import Piece, make_bars
from shm.data.segments import SegmentConfig
from shm.tokenizers.factory import TokenizerConfig, load_tokenizer, make_tokenizer


def make_piece(n_bars):
    """One quarter note per beat."""
    start = np.arange(4 * n_bars) * 480
    return Piece(part=start * 0, start=start, duration=start * 0 + 480, pitch=start * 0 + 60, bars=make_bars(n_bars * 1920))


@pytest.mark.parametrize("config", [
    TokenizerConfig(), TokenizerConfig("REMI"), TokenizerConfig("CPWord"),
    TokenizerConfig("MMM", {"base_tokenizer": "REMI"})])
def test_dataset_and_batch(config, tmp_path):
    tok = make_tokenizer(config, MusicConfig())
    dataset = SegmentDataset([make_piece(24)], tok, MusicConfig(), SegmentConfig(), seq_len=1000)
    assert len(dataset) == 2                                      # 16 bars + 8 bars
    long, short = dataset[0], dataset[1]
    assert short.tolist() == tok.encode(make_piece(8)).tolist()

    batch = make_batch([long, short], tok.pad_row)
    assert batch.shape == (2, len(long), tok.n_fields)
    assert batch[1, :len(short)].tolist() == short.tolist()
    assert batch[1, len(short):].tolist() == [tok.pad_row] * (len(long) - len(short))

    tok.save(tmp_path / "tok.json")
    assert load_tokenizer(config, tmp_path / "tok.json").encode(make_piece(8)).tolist() == short.tolist()


def test_too_long_segments_are_dropped():
    tok = make_tokenizer(TokenizerConfig(), MusicConfig())
    dataset = SegmentDataset([make_piece(24)], tok, MusicConfig(), SegmentConfig(), seq_len=34)   # 32 notes + BOS + EOS
    assert len(dataset) == 1
    assert dataset.skipped == {"longer than 34 rows": 16}
    with pytest.raises(ValueError):
        SegmentDataset([make_piece(4)], tok, MusicConfig(), SegmentConfig(), seq_len=34)


@pytest.mark.parametrize("config", [TokenizerConfig("Nope"), TokenizerConfig("note_row", {"x": 1})])
def test_bad_tokenizer(config):
    with pytest.raises(ValueError):
        make_tokenizer(config, MusicConfig())
