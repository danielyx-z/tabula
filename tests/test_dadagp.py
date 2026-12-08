"""DadaGP conversion: grid, string order, filters and splits."""

import importlib.util
from pathlib import Path

from core.fretboard import STANDARD
from core.quantise import GRID
from corpus.filter import FilterConfig, evaluate
from corpus.parse.alphatex import parse_file

SAMPLE = r"""
\title "Probe"
\tempo 100
.
\track
\instrument 25
\tuning E5 B4 G4 D4 A3 E3
\frets 24
:16 (0.1 2.3 2.4 0.5) 3.2.8{d} 4.4 | r | :8 5.6 7.4 |
"""

spec = importlib.util.spec_from_file_location(
    "preprocess_dadagp", Path(__file__).resolve().parents[1] / "scripts" / "preprocess_dadagp.py")
dadagp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dadagp)


def track(text=SAMPLE):
    (only,) = parse_file(text, "Artist/Song.tex", "Artist/Song")
    return only


def test_conversion_contract() -> None:
    notes, dropped = dadagp.convert_track(track())
    assert dropped == 0 and notes == sorted(notes, key=lambda n: (n.t, n.s, n.pitch, n.f))
    assert all(n.t % GRID == 0 and n.dur % GRID == 0 and n.dur >= GRID for n in notes)
    assert all(n.pitch == STANDARD[n.s - 1] + n.f for n in notes)
    assert [(n.s, n.f) for n in notes if n.t == 0] == [(1, 0), (3, 2), (4, 2), (5, 0)]
    assert next(n.dur for n in notes if (n.s, n.f) == (2, 3)) == 720


def test_filters_and_splits() -> None:
    config = FilterConfig(min_notes=1, min_bars=1)
    assert evaluate(track(), config) is None
    drop_d = track(SAMPLE.replace("E5 B4 G4 D4 A3 E3", "E5 B4 G4 D4 A3 D3"))
    assert evaluate(drop_d, config)[0] == "non_standard_tuning"
    keys = [f"Artist/Song{i}" for i in range(200)]
    splits = [dadagp.split_of(k) for k in keys]
    assert splits == [dadagp.split_of(k) for k in keys] and set(splits) == {"train", "valid", "test"}
    assert dadagp.song_key("Artist/Song.tex") == "Artist/Song"
