"""Step 5: the transformer.

Input at each time step = one row from the tokenizer, e.g. a note [part, bar, pos, pitch, dur].
Each field has its own embedding table; we ADD the vectors -> one vector per row.
Output: one "head" per field. Field k is predicted knowing the earlier fields of the same row
(first part, then bar, then pos, ...). That is why heads get the earlier fields added to the hidden vector.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from shm.config import Config


class SHM(nn.Module):
    def __init__(self, vocab_sizes: list[int], pad_row: list[int], config: Config = Config()):
        """The first two come from the tokenizer: SHM(tok.vocab_sizes, tok.pad_row)."""
        super().__init__()
        self.pad_row = pad_row
        self.config = config
        d = config.d_model
        self.emb = nn.ModuleList(nn.Embedding(v, d) for v in vocab_sizes)   # one table per field
        self.pos = nn.Embedding(config.seq_len, d)                          # "which row number am I"
        layer = nn.TransformerEncoderLayer(d, config.n_heads, 4 * d, config.dropout, batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, config.n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.heads = nn.ModuleList(nn.Linear(d, v) for v in vocab_sizes)   # one output layer per field

    def hidden(self, x):
        """x: (batch, time, n_fields) ints -> (batch, time, d_model) vectors."""
        T = x.shape[1]
        h = sum(emb(x[..., k]) for k, emb in enumerate(self.emb))          # add the field vectors
        h = h + self.pos(torch.arange(T, device=x.device))                 # add position in sequence
        causal = nn.Transformer.generate_square_subsequent_mask(T).to(x.device)   # can't look ahead
        return self.norm(self.blocks(h, mask=causal, is_causal=True))

    def field_logits(self, h, known, k):
        """Scores for field k. `known` = the already-decided fields 0..k-1 of the NEXT row."""
        for j, v in enumerate(known):
            h = h + self.emb[j](v)
        return self.heads[k](h)

    def loss(self, x, y, reduction: str = "mean"):
        """x = rows 0..T-1, y = rows 1..T (the next row). Sum of one cross-entropy per field, padding does not count.

        reduction: "mean" = per row, the average of each field. "sum" = all rows added up, to divide by something else.
        """
        h = self.hidden(x)
        total = 0
        for k, pad in enumerate(self.pad_row):
            logits = self.field_logits(h, [y[..., j] for j in range(k)], k)
            total = total + F.cross_entropy(logits.flatten(0, 1), y[..., k].flatten(), ignore_index=pad,
                                         reduction=reduction)
        return total
