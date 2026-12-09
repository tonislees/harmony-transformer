import numpy as np
import pytest
import torch
from music21 import converter

from shm.coach import save_safely
from shm.composer import Composer, write_musicxml
from shm.config import Config
from shm.data.piece import Piece
from shm.model import SHM
from shm.tokenizers.factory import make_tokenizer

SMALL = Config(d_model=16, n_heads=2, n_layers=1, seq_len=30)


def make_composer(format_name="note_row"):
    tok = make_tokenizer(Config(tokenizer=format_name))
    return Composer(SHM(tok.vocab_sizes, tok.pad_row, SMALL), tok)


@pytest.mark.parametrize("format_name", ["note_row", "REMI", "CPWord"])
def test_loaded_composer_writes_the_same_piece(format_name, tmp_path):
    composer = make_composer(format_name)
    composer.tok.save(tmp_path / "tokenizer.json")
    SMALL.save(tmp_path / "config.json")
    save_safely(composer.model.state_dict(), tmp_path / "model.pt")
    again = Composer.load(tmp_path)
    assert again.model.config == SMALL
    pieces = []
    for c in (composer, again):
        torch.manual_seed(0)
        pieces.append(c.compose())
    assert pieces[0].pitch.tolist() == pieces[1].pitch.tolist()


def test_stops_at_the_end_row_or_when_full():
    composer = make_composer()
    first_head = composer.model.heads[0]
    end = composer.tok.eos_row[0]
    with torch.no_grad():
        first_head.bias[end] = 1000.0                             # always says "end"
        assert len(composer.compose().pitch) == 0
        first_head.bias[end] = -1000.0                            # never says "end"
        assert len(composer.compose().pitch) < SMALL.seq_len


@pytest.mark.parametrize("format_name", ["note_row", "REMI", "BEAT"])
def test_continues_a_piece(format_name):
    """With a model that says "end" right away, only the start comes back. A start that is too long is an error."""
    start = Piece(part=np.zeros(4, int), start=np.arange(4) * 480, duration=np.full(4, 480),
                  pitch=np.array([60, 62, 64, 65]), bars=np.array([[0, 4, 4]]))
    composer = make_composer(format_name)
    with torch.no_grad():
        composer.model.heads[0].bias[composer.tok.eos_row[0]] = 1000.0
    assert composer.compose(start=start).pitch.tolist() == [60, 62, 64, 65]
    long = Piece(part=np.zeros(40, int), start=np.arange(40) * 480, duration=np.full(40, 480),
                 pitch=np.full(40, 60), bars=np.array([[i * 1920, 4, 4] for i in range(10)]))
    with pytest.raises(ValueError):
        composer.compose(start=long)


def test_temperature_must_be_positive():
    with pytest.raises(ValueError):
        make_composer().compose(temperature=0)


def test_write_musicxml(tmp_path):
    """Two parts, a bar of 3/4 and a bar of 4/4: the same notes and time signatures come back."""
    out = tmp_path / "x.musicxml"
    write_musicxml(Piece(part=np.array([0, 1, 0]), start=np.array([0, 0, 1440]), duration=np.array([480, 960, 120]),
                         pitch=np.array([60, 48, 62]), bars=np.array([[0, 3, 4], [1440, 4, 4]])), out)
    parts = converter.parse(out, forceSource=True, storePickle=False).parts
    assert [[(n.offset, n.quarterLength, n.pitch.midi) for n in p.flatten().notes] for p in parts] == [
        [(0, 1, 60), (3, 0.25, 62)], [(0, 2, 48)]]
    assert [t.ratioString for t in parts[0].flatten().getElementsByClass("TimeSignature")] == ["3/4", "4/4"]
