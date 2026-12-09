"""Step 6: train.  Run:  python -m shm.train   (SHM_SOURCE=bach python -m shm.train for the chorales)

Prints train and held-out loss in bits per note after every epoch and keeps the model with the
lowest held-out loss in data/model.pt.
"""
import math
import torch
from torch.utils.data import DataLoader
from .config import BATCH_SIZE, EPOCHS, LR, DATA_DIR
from .dataset import get_data
from .model import SHM, target_mask


@torch.no_grad()
def bits_per_note(model, data, device, batch_size=64):
    model.eval()
    total, rows = 0.0, 0.0
    for i in range(0, len(data), batch_size):
        b = data[i:i + batch_size].to(device)
        x, y = b[:, :-1], b[:, 1:]
        mask = target_mask(y)
        total += (model.row_nll(x, y) * mask).sum().item()
        rows += mask.sum().item()
    model.train()
    return total / rows / math.log(2)


def main():
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = get_data()
    train, held = data["train"], data["held"]
    print("train pieces:", len(train), "held-out pieces:", len(held), "device:", device)
    model = SHM().to(device)
    print("parameters:", sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True)
    best = float("inf")
    for epoch in range(EPOCHS):
        for batch in loader:
            batch = batch.to(device)
            loss = model.loss(batch[:, :-1], batch[:, 1:])   # predict each next row from the rows before it
            opt.zero_grad()
            loss.backward()
            opt.step()
        tr, he = bits_per_note(model, train, device), bits_per_note(model, held, device)
        mark = ""
        if he < best:
            best, mark = he, "  (saved)"
            torch.save(model.state_dict(), DATA_DIR / "model.pt")
        print(f"epoch {epoch + 1:3d}: train {tr:.2f}  held-out {he:.2f} bits/note{mark}")
    print(f"best held-out: {best:.2f} bits/note")


if __name__ == "__main__":
    main()
