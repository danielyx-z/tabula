"""Downstroke detection and the same-pitch overlap fix in the MIDI writer."""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _render(tmp_path: Path, stagger: float, reverse: bool):
    import librosa
    import pretty_midi

    from audio.synth import render_midi_file_to_wav

    pm = pretty_midi.PrettyMIDI(initial_tempo=120)
    inst = pretty_midi.Instrument(program=24)
    pm.instruments.append(inst)
    chord = sorted([45, 52, 57, 61, 64], reverse=reverse)
    when = 1.0
    for k, pitch in enumerate(chord):
        inst.notes.append(pretty_midi.Note(90, pitch, when + k * stagger, when + 1.2))
    midi = tmp_path / "chord.mid"
    wav = tmp_path / "chord.wav"
    pm.write(str(midi))
    render_midi_file_to_wav(midi, wav, sr=22050)
    audio, sr = librosa.load(str(wav), sr=22050)
    return audio, sr, when


@pytest.mark.skipif(shutil.which("fluidsynth") is None, reason="needs FluidSynth")
def test_a_low_to_high_cascade_is_a_downstroke(tmp_path: Path) -> None:
    from tabfeatures.strum import is_downstroke

    audio, sr, when = _render(tmp_path, stagger=0.04, reverse=False)
    found = is_downstroke(audio, sr, when, 5)
    assert found is not None and found["direction"] == "down"


@pytest.mark.skipif(shutil.which("fluidsynth") is None, reason="needs FluidSynth")
def test_block_chords_and_upstrokes_are_not_marked(tmp_path: Path) -> None:
    from tabfeatures.strum import is_downstroke

    for stagger, reverse in ((0.0, False), (0.04, True)):
        audio, sr, when = _render(tmp_path, stagger=stagger, reverse=reverse)
        assert is_downstroke(audio, sr, when, 5) is None


def test_two_note_chords_are_never_a_strum() -> None:
    from tabfeatures.strum import is_downstroke

    assert is_downstroke(np.zeros(22050, dtype=np.float32), 22050, 0.5, 2) is None


def test_repeated_pitch_on_a_string_keeps_its_length(tmp_path: Path) -> None:
    """A 20-tick overlap used to cut the *second* note to 15 ms in the MIDI."""
    import pretty_midi

    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("m2t", ROOT / "scripts" / "midi2tab.py")
    module = importlib.util.module_from_spec(spec)
    old_argv = sys.argv
    sys.argv = ["midi2tab"]
    try:
        spec.loader.exec_module(module)
    finally:
        sys.argv = old_argv

    notes = [
        {"t": 0, "dur": 1000, "pitch": 58, "s": 4, "f": 2},
        {"t": 980, "dur": 600, "pitch": 58, "s": 4, "f": 2},
    ]
    out = tmp_path / "overlap.mid"
    module.write_tab_midi(out, notes, bpm=120.0)
    written = sorted(
        (n.start, n.end)
        for inst in pretty_midi.PrettyMIDI(str(out)).instruments
        for n in inst.notes
    )
    assert len(written) == 2
    first, second = written
    assert second[1] - second[0] > 0.25  # the repeated note keeps its length
    assert first[1] <= second[0] + 1e-6  # and the first ends at its onset
