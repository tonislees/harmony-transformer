"""Step 6: train.  Run:  python -m shm.train"""
import torch
from torch.utils.data import DataLoader
from .config import BATCH_SIZE, EPOCHS, LR, DATA_DIR
from .data.dataset import get_data
from .model import SHM


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = get_data()
    print("pieces:", len(data), "device:", device)
    model = SHM().to(device)
    print("parameters:", sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    loader = DataLoader(data, batch_size=BATCH_SIZE, shuffle=True)
    for epoch in range(EPOCHS):
        total = 0
        for batch in loader:
            batch = batch.to(device)
            loss = model.loss(batch[:, :-1], batch[:, 1:])   # predict each next row from the rows before it
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        print(f"epoch {epoch + 1}: loss {total / len(loader):.3f}")
        torch.save(model.state_dict(), DATA_DIR / "model.pt")   # save after every epoch


if __name__ == "__main__":
    main()
