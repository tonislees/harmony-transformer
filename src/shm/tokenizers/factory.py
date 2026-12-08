from dataclasses import dataclass, field
from pathlib import Path

import miditok

from shm.config import MusicConfig
from shm.tokenizers.base import SymMusicTokenizer
from shm.tokenizers.miditok_wrapper import MidiTokTokenizer
from shm.tokenizers.note_row import NoteRowTokenizer


@dataclass(frozen=True)
class TokenizerConfig:
    """Which tokenizer to use: "note_row" (our own) or the name of a MidiTok format, e.g. "REMI"."""
    format: str = NoteRowTokenizer.name
    settings: dict = field(default_factory=dict)   # extra options for MidiTok, e.g. {"base_tokenizer": "REMI"} for MMM


def make_tokenizer(config: TokenizerConfig, music: MusicConfig) -> SymMusicTokenizer:
    if config.format == NoteRowTokenizer.name:
        if config.settings:
            raise ValueError(f"note_row has no extra settings, got {config.settings}")
        return NoteRowTokenizer(music)
    found = getattr(miditok, config.format, None)
    if not (isinstance(found, type) and issubclass(found, miditok.MusicTokenizer)):
        raise ValueError(f"unknown tokenizer format: {config.format}")
    return MidiTokTokenizer.create(config.format, music, **config.settings)


def load_tokenizer(config: TokenizerConfig, path: Path) -> SymMusicTokenizer:
    """Rebuild a tokenizer that was made from this config and written by its save method."""
    return (NoteRowTokenizer if config.format == NoteRowTokenizer.name else MidiTokTokenizer).load(path)
