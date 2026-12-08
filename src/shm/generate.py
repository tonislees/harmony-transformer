"""Step 7: write a new piece.  Run:  python -m shm.generate   (makes output/sample.musicxml)"""
from pathlib import Path
import torch
from .config import SEQ_LEN, DATA_DIR
from .model import SHM
from shm.tokenizers.base import PAD_ROW, decode
from .decoder import write_musicxml


def load_model():
    model = SHM()
    model.load_state_dict(torch.load(DATA_DIR / "model.pt", map_location="cpu"))
    return model.eval()


@torch.no_grad()
def generate_notes(model, temperature=1.0):
    x = torch.tensor([[PAD_ROW]])                            # start with just the start row, shape (1,1,5)
    for _ in range(SEQ_LEN - 1):
        h = model.hidden(x)[:, -1]                           # vector summarising everything so far
        row = []
        for k in range(5):                                   # pick the 5 fields one after another
            known = [torch.tensor([v]) for v in row]
            probs = torch.softmax(model.field_logits(h, known, k) / temperature, dim=-1)
            row.append(torch.multinomial(probs, 1).item())   # random pick, weighted by probability
        if row[0] == PAD_ROW[0]:                             # model said "end of piece"
            break
        x = torch.cat([x, torch.tensor([[row]])], dim=1)
    return decode(x[0].tolist())


if __name__ == "__main__":
    notes = generate_notes(load_model())
    Path("output").mkdir(exist_ok=True)
    write_musicxml(notes, "output/sample.musicxml")
    print("wrote output/sample.musicxml with", len(notes), "notes")
