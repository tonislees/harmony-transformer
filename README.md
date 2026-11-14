# harmony-transformer (SHM)

Small Harmony Model: a transformer that writes multi-part music as a score.

Pipeline: MIDI / MusicXML -> tokens -> transformer -> tokens -> MusicXML

## Layout
- `scripts/stats.py`          count files in `data/` and peek at a few
- `src/shm/tokenizer.py`      toy tokenizer (notes <-> tokens)
- `tests/test_tokenizer.py`   round-trip test

## Quick start
    pip install -r requirements.txt
    download to data folder: https://zenodo.org/records/15571083 mxl.tar.gz
    python scripts/stats.py
    python tests/test_tokenizer.py
