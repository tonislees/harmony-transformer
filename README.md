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
scripts/build_pieces.py    downloaded scores -> data/pieces/pdmx, which training reads
scripts/peek.py            print the time signature, key and first notes of one .mxl song
configs/                   one .toml file per experiment, with only what differs from the defaults in config.py
slurm/                     job scripts for the UT Rocket cluster: sbatch slurm/train_job.sh --config medium
logs/                      output of the Slurm jobs (not in git)
src/shm/config.py          Config: all settings of an experiment in one place
src/shm/data/              piece.py (shared music format), piece_store.py (pieces on disk),
                           loaders/ (dataset files -> pieces),
                           split.py (train/validation/test), segments.py (pieces -> 16-bar segments),
                           dataset.py (segments -> token batches)
src/shm/tokenizers/        pieces <-> rows of integers (note_row, MidiTok formats)
src/shm/model.py           the small transformer
src/shm/coach.py           Coach: training loop, saving and resuming runs, loss history (history.json)
src/shm/train.py           puts the data, model and Coach together
src/shm/composer.py        Composer: writes new pieces with a trained model. write_musicxml: piece -> file
src/shm/generate.py        write one new piece to a MusicXML file
src/shm/eval.py            compare generated with real pieces (validity, METRICS such as pitch class entropy)
tests/                     small tests for every module
docs/                      guide and figures
data/                      datasets (not in git)
```

## Quick start

```
pip install -e .
python scripts/download_pdmx_subset.py --max-files 500   # 0 = the whole subset
python scripts/build_pieces.py                           # a minute or two for 500 scores
python scripts/peek.py
pytest -q tests
python -m shm.train        # saved in data/runs/default. Continue a stopped run with --resume
python -m shm.train --config medium   # the settings in configs/medium.toml
python -m shm.generate     # writes output/sample.musicxml
python -m shm.eval
```

## Status

- [x] PDMX download, pieces, segments, tokens, train/validation/test split
- [x] Round-trip check on PDMX (score -> tokens -> score)
- [x] Model, training with resume, generating, comparing with real pieces
- [ ] First real training run on the whole subset
- [ ] 3/4, 2/4 and 6/8 in the note_row tokenizer
- [ ] Header for control (key, time signature, instruments)

For now: 4/4 only, at most 4 parts, and pieces are cut into segments of 8 to 16 bars in C major / A minor.
