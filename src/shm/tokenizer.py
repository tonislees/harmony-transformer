"""Toy tokenizer. A piece is a header plus a list of notes.

Note = (part, bar, pos, pitch, dur)
  part  0..N   which instrument line
  bar   0..    bar number
  pos   0..15  position in the bar (16th-note grid, assumes 4/4)
  pitch 0..127 MIDI pitch
  dur   1..16  length in 16ths

Tokens are plain strings, e.g. "KEY_C", "MODE_major", "BAR_0", "POS_4", "PART_1", "PITCH_60", "DUR_4".
One note = 5 tokens (PART, BAR, POS, PITCH, DUR), sorted by time.
"""

def encode(notes, key="C", mode="major", time_sig="4/4"):
    tokens = ["<bos>", f"KEY_{key}", f"MODE_{mode}", f"TS_{time_sig}"]
    for part, bar, pos, pitch, dur in sorted(notes, key=lambda n: (n[1], n[2], n[0], n[3])):
        tokens += [f"PART_{part}", f"BAR_{bar}", f"POS_{pos}", f"PITCH_{pitch}", f"DUR_{dur}"]
    tokens.append("<eos>")
    return tokens


def decode(tokens):
    header, notes = {}, []
    cur = {}
    for t in tokens:
        if t in ("<bos>", "<eos>"):
            continue
        name, _, val = t.partition("_")
        if name in ("KEY", "MODE", "TS"):
            header[name] = val
        elif name in ("PART", "BAR", "POS", "PITCH", "DUR"):
            cur[name] = int(val)
            if name == "DUR":
                notes.append((cur["PART"], cur["BAR"], cur["POS"], cur["PITCH"], cur["DUR"]))
                cur = {}
    return header, notes


def build_vocab(token_lists):
    vocab = ["<pad>"] + sorted({t for ts in token_lists for t in ts})
    return {t: i for i, t in enumerate(vocab)}
