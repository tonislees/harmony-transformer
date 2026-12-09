"""Step 7: write a new piece.  Run:  python -m shm.generate   (makes output/sample.musicxml)"""
from pathlib import Path
import torch
from .config import SEQ_LEN, DATA_DIR
from .model import SHM
from .tokenizer import PAD_ROW, decode
from .decoder import write_musicxml


def load_model(path=None):
    model = SHM()
    model.load_state_dict(torch.load(path or DATA_DIR / "model.pt", map_location="cpu"))
    return model.eval()


@torch.no_grad()
def generate_notes(model, temperature=1.0, generator=None):
    x = torch.tensor([[PAD_ROW]])                            # start with just the start row, shape (1,1,5)
    for _ in range(SEQ_LEN - 1):
        h = model.hidden(x)[:, -1]                           # vector summarising everything so far
        row = []
        for k in range(5):                                   # pick the 5 fields one after another
            known = [torch.tensor([v]) for v in row]
            logits = model.field_logits(h, known, k) / temperature
            if k > 0:
                if row[0] == PAD_ROW[0]:                     # end row: the other fields are PAD too
                    row.append(PAD_ROW[k]); continue
                logits[..., PAD_ROW[k]] = float("-inf")      # a real note cannot have a PAD field
            probs = torch.softmax(logits, dim=-1)
            row.append(torch.multinomial(probs, 1, generator=generator).item())   # random pick, weighted by probability
        if row[0] == PAD_ROW[0]:                             # model said "end of piece"
            break
        x = torch.cat([x, torch.tensor([[row]])], dim=1)
    return decode(x[0].tolist())


if __name__ == "__main__":
    notes = generate_notes(load_model())
    Path("output").mkdir(exist_ok=True)
    write_musicxml(notes, "output/sample.musicxml")
    print("wrote output/sample.musicxml with", len(notes), "notes")
