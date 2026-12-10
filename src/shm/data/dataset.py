from collections import Counter
from collections.abc import Iterable

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from tqdm import tqdm

from shm.config import Config
from shm.data.piece import Piece
from shm.data.segments import cut_segments
from shm.tokenizers.base import SymMusicTokenizer


class SegmentDataset(Dataset[torch.Tensor]):
    """Training examples for a DataLoader: dataset[i] is one tokenized segment, a tensor of shape (time, n_fields).

    All pieces are cut and tokenized at the start and kept in memory. Segments longer than
    config.seq_len rows are dropped.
    Examples have different lengths, so the DataLoader needs make_batch as its collate_fn.
    """

    def __init__(self, pieces: Iterable[Piece], tok: SymMusicTokenizer, config: Config):
        self.examples: list[torch.Tensor] = []
        self.skipped = Counter()   # how many bars were dropped and why, {reason: bars}
        self.notes = 0             # in all examples together
        for piece in tqdm(pieces, desc="tokenizing"):
            for segment in cut_segments(piece, config, self.skipped):
                rows = tok.encode(segment)
                if len(rows) > config.seq_len:
                    self.skipped[f"longer than {config.seq_len} rows"] += len(segment.bars)
                else:
                    self.examples.append(torch.tensor(rows, dtype=torch.int32))
                    self.notes += len(segment.pitch)
        if not self.examples:
            raise ValueError(f"no examples left, use more pieces. Skipped bars: {dict(self.skipped)}")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, i: int) -> torch.Tensor:
        return self.examples[i]


def make_batch(examples: list[torch.Tensor], pad_row: list[int]) -> torch.Tensor:
    """Examples -> (batch, time, n_fields). Short ones are filled up with pad_row."""
    lengths = torch.tensor([len(e) for e in examples])
    batch = pad_sequence(examples, batch_first=True).long()
    batch[torch.arange(batch.shape[1]) >= lengths[:, None]] = torch.tensor(pad_row)
    return batch
