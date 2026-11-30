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
def test_a_clear_low_to_high_cascade_is_marked(tmp_path: Path) -> None:
    from tabfeatures.strum import is_downstroke

    audio, sr, when = _render(tmp_path, stagger=0.04, reverse=False)
    found = is_downstroke(audio, sr, when, 5)
    assert found is not None and found["direction"] == "down"


@pytest.mark.skipif(shutil.which("fluidsynth") is None, reason="needs FluidSynth")
def test_block_chords_are_not_marked(tmp_path: Path) -> None:
    from tabfeatures.strum import is_downstroke

    audio, sr, when = _render(tmp_path, stagger=0.0, reverse=False)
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


def test_downstroke_staggers_a_chord_low_to_high_and_keeps_the_rest() -> None:
    import pretty_midi

    from tabfeatures.performance import add_dead_notes, stagger_downstrokes

    pm = pretty_midi.PrettyMIDI(initial_tempo=120)
    inst = pretty_midi.Instrument(program=24)
    pm.instruments.append(inst)
    for pitch in (64, 43, 50, 59):           # a 4-note chord at 1.0 s
        inst.notes.append(pretty_midi.Note(90, pitch, 1.0, 2.0))
    inst.notes.append(pretty_midi.Note(90, 52, 3.0, 4.0))   # a lone note
    tick = int(round(1.0 / (60.0 / 120.0) * 960))            # 1.0 s at 120 BPM
    assert stagger_downstrokes(pm, [tick]) == 1
    chord = sorted((n for n in inst.notes if n.start < 2.0), key=lambda n: n.start)
    assert [n.pitch for n in chord] == [43, 50, 59, 64]       # bass string first
    assert chord[0].start == pytest.approx(1.0)               # downstroke starts on time
    assert all(b.start > a.start for a, b in zip(chord, chord[1:]))
    assert chord[-1].start - chord[0].start <= 0.09 + 1e-6
    assert [n.start for n in inst.notes if n.pitch == 52] == [3.0]

    assert add_dead_notes(pm, [{"t": 960, "dur": 240, "s": 1}], capo=0) == 1
    muted = pm.instruments[-1]
    assert muted.program == 28 and muted.notes[0].pitch == 40


def test_dead_note_replaces_its_pitched_note_and_is_a_short_hit() -> None:
    """The pitched note a dead note came from must not keep sounding."""
    import pretty_midi

    from tabfeatures.performance import add_dead_notes, remove_notes

    pm = pretty_midi.PrettyMIDI(initial_tempo=120)
    string1 = pretty_midi.Instrument(program=24, name="string 1")
    string3 = pretty_midi.Instrument(program=24, name="string 3")
    pm.instruments += [string1, string3]
    string1.notes.append(pretty_midi.Note(90, 43, 1.0, 2.0))   # becomes the dead note
    string3.notes.append(pretty_midi.Note(90, 55, 1.0, 2.0))   # stays: a real chord tone
    tick = 1920  # 1.0 s at 120 BPM / 960 PPQ
    assert remove_notes(pm, [{"t": tick, "s": 1, "pitch": 43}]) == 1
    assert [n.pitch for n in string1.notes] == []
    assert [n.pitch for n in string3.notes] == [55]

    # Two dead entries on one onset make one hit, and the hit is short.
    added = add_dead_notes(
        pm,
        [{"t": tick, "dur": 960, "s": 1}, {"t": tick, "dur": 960, "s": 2}],
    )
    assert added == 1
    hit = pm.instruments[-1].notes[0]
    assert hit.end - hit.start <= 0.09 + 1e-9
