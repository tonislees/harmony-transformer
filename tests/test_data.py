from glob import glob
from shm.config import DATA_DIR
from shm.data.old_notes import load_notes

def test_load_one_file():
    paths = glob(str(DATA_DIR / "mxl" / "**" / "*.mxl"), recursive=True)
    if not paths:
        return                                         # no data downloaded yet: nothing to test
    notes = load_notes(paths[0])
    assert all(len(n) == 5 for n in notes)
