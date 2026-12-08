import torch
from shm.model import SHM
from shm.tokenizers.base import encode

def test_loss_runs():
    x = torch.tensor([encode([(0, 0, 0, 60, 4), (0, 0, 4, 62, 4)])])   # batch of 1 piece
    loss = SHM().loss(x[:, :-1], x[:, 1:])
    assert loss.item() > 0
