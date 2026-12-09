"""The floor: two simple counting models with no transformer. If SHM does not beat these, it is not learning.

- unigram: each field of a note is drawn from how often each value appears in the training data.
- markov:  each field is drawn from how often each value follows the same field of the previous note
           (for example: pitch given the previous pitch, bar given the previous bar).

Both give a loss in the same unit as the transformer (bits per note row, end row included),
so the numbers can be compared directly.
"""
import math
import torch
from .tokenizer import VOCAB, PAD_ROW, decode
from .config import SEQ_LEN

ALPHA = 0.1   # add-alpha smoothing so unseen values do not get probability 0


def valid_pairs(data):
    """(previous row, next row) pairs for real targets: notes and the first end row."""
    x, y = data[:, :-1], data[:, 1:]
    is_pad = (y[..., 0] == PAD_ROW[0]).long()
    keep = is_pad.cumsum(dim=1) <= 1
    return x[keep], y[keep]


class Floor:
    def __init__(self, train, kind="markov"):
        self.kind = kind
        prev, nxt = valid_pairs(train)
        self.logp = []
        for k, v in enumerate(VOCAB):
            if kind == "unigram":
                c = torch.bincount(nxt[:, k], minlength=v).float().unsqueeze(0).expand(v, v)
            else:
                c = torch.zeros(v, v)
                c.index_put_((prev[:, k], nxt[:, k]), torch.ones(len(prev)), accumulate=True)
            c = c + ALPHA
            self.logp.append((c / c.sum(dim=1, keepdim=True)).log())    # row = previous value

    def bits_per_note(self, data):
        prev, nxt = valid_pairs(data)
        nats = sum(self.logp[k][prev[:, k], nxt[:, k]] for k in range(5))
        return -nats.mean().item() / math.log(2)

    def generate_notes(self, gen=None):
        rows = [PAD_ROW]
        for _ in range(SEQ_LEN - 1):
            prev, row = rows[-1], []
            for k in range(5):
                p = self.logp[k][prev[k]].exp().clone()
                if k > 0:
                    if row[0] == PAD_ROW[0]:
                        row.append(PAD_ROW[k]); continue
                    p[PAD_ROW[k]] = 0                              # a real note cannot have a PAD field
                row.append(torch.multinomial(p, 1, generator=gen).item())
            if row[0] == PAD_ROW[0]:
                break
            rows.append(row)
        return decode(rows)
