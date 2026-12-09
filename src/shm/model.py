"""Step 5: the transformer.

Input at each time step = one note row [part, bar, pos, pitch, dur].
Each of the 5 fields has its own embedding table; we ADD the 5 vectors -> one vector per note.
Output: 5 "heads" (one per field). Field k is predicted knowing the earlier fields of the same note
(first part, then bar, then pos, ...). That is why heads get the earlier fields added to the hidden vector.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .config import D_MODEL, N_HEADS, N_LAYERS, DROPOUT, SEQ_LEN
from .tokenizer import VOCAB


class SHM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.ModuleList(nn.Embedding(v, D_MODEL) for v in VOCAB)   # one table per field
        self.pos = nn.Embedding(SEQ_LEN, D_MODEL)                          # "which note number am I"
        layer = nn.TransformerEncoderLayer(D_MODEL, N_HEADS, 4 * D_MODEL, DROPOUT,
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, N_LAYERS, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(D_MODEL)
        self.heads = nn.ModuleList(nn.Linear(D_MODEL, v) for v in VOCAB)   # one output layer per field

    def hidden(self, x):
        """x: (batch, time, 5) ints -> (batch, time, D_MODEL) vectors."""
        T = x.shape[1]
        h = sum(self.emb[k](x[..., k]) for k in range(5))                  # add the 5 field vectors
        h = h + self.pos(torch.arange(T, device=x.device))                 # add position in sequence
        causal = nn.Transformer.generate_square_subsequent_mask(T).to(x.device)   # can't look ahead
        return self.norm(self.blocks(h, mask=causal, is_causal=True))

    def field_logits(self, h, known, k):
        """Scores for field k. `known` = the already-decided fields 0..k-1 of the NEXT note."""
        for j, v in enumerate(known):
            h = h + self.emb[j](v)
        return self.heads[k](h)

    def row_nll(self, x, y):
        """Loss (in nats) for every target row: sum over the 5 fields. Shape (batch, time)."""
        h = self.hidden(x)
        total = 0
        for k in range(5):
            logits = self.field_logits(h, [y[..., j] for j in range(k)], k)
            total = total + F.cross_entropy(logits.transpose(1, 2), y[..., k], reduction="none")
        return total

    def loss(self, x, y):
        """x = rows 0..T-1, y = rows 1..T (the next row). Mean loss per note row.
        Only notes and the first end row count; the padding after the end is ignored."""
        nll = self.row_nll(x, y)
        mask = target_mask(y)
        return (nll * mask).sum() / mask.sum()


def target_mask(y):
    """1 for real note rows and the first PAD row (= "end of piece"), 0 for the padding after it."""
    is_pad = (y[..., 0] == VOCAB[0] - 1).long()
    return (is_pad.cumsum(dim=1) <= 1).float()
