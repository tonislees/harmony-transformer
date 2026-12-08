import pytest
import torch
from shm.config import Config
from shm.data.dataset import make_batch
from shm.model import SHM
from shm.tokenizers.factory import make_tokenizer


@pytest.mark.parametrize("format_name", ["note_row", "REMI", "CPWord"])   # 5 fields, 1 field, MidiTok with several
def test_loss_ignores_padding(format_name):
    tok = make_tokenizer(Config(tokenizer=format_name))
    model = SHM(tok.vocab_sizes, tok.pad_row).eval()
    short = torch.tensor([tok.bos_row, [3] * tok.n_fields, tok.eos_row])
    long = torch.cat([short, short])
    alone = make_batch([short], tok.pad_row)
    padded = make_batch([short, long], tok.pad_row)[:1]
    assert padded.shape[1] == 6
    loss, padded_loss = (model.loss(b[:, :-1], b[:, 1:]) for b in (alone, padded))
    assert loss.item() > 0
    assert torch.isclose(loss, padded_loss, atol=1e-4)


def test_cannot_look_ahead():
    model = SHM([7, 9], pad_row=[6, 8]).eval()
    x = torch.randint(0, 6, (1, 10, 2))
    changed = x.clone()
    changed[0, 5:] = 0
    assert torch.allclose(model.hidden(x)[:, :5], model.hidden(changed)[:, :5], atol=1e-5)
