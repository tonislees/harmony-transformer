# Small Harmony Model (SHM)

A small transformer that writes multi-part music as a **score** (not audio).
Course project for MTAT.06.055 Transformers, University of Tartu, autumn 2026.

The output is MusicXML, so a musician can read, play and fix it. Audio quality does not matter.

## How it works

```
MIDI / MusicXML  ->  clean + filter  ->  tokens  ->  transformer  ->  new tokens  ->  decoder  ->  MusicXML score
```

The transformer is the easy part (a small GPT-style model, about 20M parameters). The hard parts are
the data, the token format, and getting back to a valid score.

## Key ideas

- **One note per position.** All facts about a note (part, bar, position, pitch, duration) sit in one
  position of the sequence, like Octuple and the Multitrack Music Transformer. Much shorter lists than
  REMI (6 vs 33 tokens for the same 6 notes), so more music fits in the context window.
- **Fields chosen one after another** (part, bar, position, pitch, duration), each seeing the earlier
  ones. Impossible values are blocked while sampling.
- **Time grid.** Each bar is cut into grid slots (the toy tokenizer uses 4 per beat, 16 per 4/4 bar).
  A note is described by the slot where it starts and how many slots it lasts.
- **Header for control.** Key, mode, time signature, length and instruments go at the start.
  Simple option: write in C major / A minor and transpose at the end.
- **Decoder.** Tokens -> note list -> MusicXML via music21. Needs pitch spelling, ties, rests and
  tuplets. MuseScore is the validity check: if it cannot open the file, the file is invalid.

## Data

| Dataset | Format | Size | Notes |
|---|---|---|---|
| PDMX | MusicXML | 254,077 scores | Public domain / CC-0. Use the `no_license_conflict` subset (222,856). Rated + deduplicated (~13K) gave the best model in the paper. |
| GigaMIDI | MIDI | 1.4M (v1.0) / 2.1M (v2.0) files | Gated, non-commercial research only. Drop drums-only files. Check the NOMML score on non-piano tracks before trusting it. |

PDMX is the core data (build and test everything here first). GigaMIDI is for scaling up later.

## Scope: keep it narrow

Multi-part data is scarce (over half of PDMX is solo works, over 90% of pieces have fewer than 5 tracks).
Ways to work around it:

- one ensemble (e.g. solo piano or a small group) and/or one genre
- fixed 4/4, fixed key (C major / A minor), fixed length (8 to 16 bars)
- drop drums, dynamics, tuplets, off-grid pieces; ignore voices inside a part
- pretrain on everything clean, fine-tune on the narrow slice
- keep the model around 20M parameters

Count pieces per ensemble and genre in `PDMX.csv` before choosing.

## Evaluation

Validity rate (share of outputs MuseScore opens), held-out loss, pitch class entropy / scale consistency /
groove consistency compared with real data (closer to real is better, not higher), control checks
(right key, full bars, right instruments), a copy check against training pieces, and a few rendered
scores. Optional: a small blind test with people who read music.

## Main risks

1. **Data cleaning and quantization** take longer than planned. Work on a small sample first.
2. **Token format choices are hard to change later.** Tokenize from one shared note table and version the tokenizer.
3. **The decoder writes invalid or ugly MusicXML.** Prove the round trip (score -> tokens -> score) on Bach chorales and a few hundred PDMX scores before training.

## Repo

```
scripts/download_pdmx_subset.py   download only some scores of one subset, needs nothing else
scripts/download_pdmx.py   download whole PDMX files from Zenodo (resumable)
scripts/stats.py           count files in data/
scripts/peek.py            print the time signature, key and first notes of one .mxl song
src/shm/config.py          DATA_DIR, MusicConfig (grid, parts, bars), model and training numbers
src/shm/data/              piece.py (shared music format), piece_store.py (pieces on disk),
                           loaders/ (dataset files -> pieces),
                           split.py (train/validation/test), segments.py (pieces -> 16-bar segments),
                           dataset.py (segments -> token batches)
src/shm/tokenizers/        pieces <-> rows of integers (note_row, MidiTok formats)
src/shm/decoder.py         piece -> MusicXML file
src/shm/model.py           the small transformer
src/shm/train.py           training loop
src/shm/generate.py        write a new piece
src/shm/eval.py            validity and pitch class entropy
tests/                     small tests for tokenizer, data, model, decoder
docs/                      guide and figures
data/                      datasets (not in git)
```

## Quick start

```
pip install -e .
python scripts/download_pdmx_subset.py --max-files 500   # 0 = the whole subset
python -c "from shm.config import DATA_DIR; from shm.data.loaders.pdmx import PdmxLoader; PdmxLoader().save(DATA_DIR / 'pieces/pdmx')"
python scripts/peek.py
pytest -q tests
python -m shm.train
python -m shm.generate     # writes output/sample.musicxml
python -m shm.eval
```

## Status

- [x] Repo skeleton, resumable PDMX download
- [x] Scaffold for every step: data, tokenizer, decoder, dataset, model, train, generate, eval
- [ ] Run the tests and fix whatever breaks on real files
- [ ] Round-trip check on Bach chorales and PDMX (score -> tokens -> score)
- [ ] Filter to 4/4 pieces using `PDMX.csv`
- [ ] Header for control (key, time signature, instruments)
- [ ] First training run, then compare with the real data using `eval.py`

The scaffold assumes 4/4, at most 4 parts and the first 16 bars of each piece.
