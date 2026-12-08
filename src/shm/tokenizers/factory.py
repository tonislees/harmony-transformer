import json
from pathlib import Path

import miditok

from shm.config import Config
from shm.tokenizers.base import SymMusicTokenizer
from shm.tokenizers.miditok_wrapper import MidiTokTokenizer
from shm.tokenizers.note_row import NoteRowTokenizer


def make_tokenizer(config: Config) -> SymMusicTokenizer:
    """The tokenizer that config.tokenizer names: "note_row" or a MidiTok format."""
    if config.tokenizer == NoteRowTokenizer.name:
        if config.tokenizer_settings:
            raise ValueError(f"note_row has no extra settings, got {config.tokenizer_settings}")
        return NoteRowTokenizer(config)
    found = getattr(miditok, config.tokenizer, None)
    if not (isinstance(found, type) and issubclass(found, miditok.MusicTokenizer)):
        raise ValueError(f"unknown tokenizer: {config.tokenizer}")
    return MidiTokTokenizer.create(config.tokenizer, config, **config.tokenizer_settings)


def load_tokenizer(path: Path) -> SymMusicTokenizer:
    """Rebuild any tokenizer that was written by its save method."""
    is_miditok = "tokenization" in json.loads(Path(path).read_text())   # only MidiTok files say which format they are
    return (MidiTokTokenizer if is_miditok else NoteRowTokenizer).load(path)
