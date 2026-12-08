"""FluidSynth rendering: level, determinism and the stereo downmix."""

from __future__ import annotations

import numpy as np
import pretty_midi
import soundfile as sf

from audio.synth import render_midi_file_to_wav


def render(tmp_path, notes, name="a"):
    midi = pretty_midi.PrettyMIDI()
    guitar = pretty_midi.Instrument(program=24)
    guitar.notes = [pretty_midi.Note(90, p, start, end) for p, start, end in notes]
    midi.instruments.append(guitar)
    midi.write(str(tmp_path / f"{name}.mid"))
    render_midi_file_to_wav(tmp_path / f"{name}.mid", tmp_path / f"{name}.wav")
    return sf.read(str(tmp_path / f"{name}.wav"), dtype="float32")


def test_chord_is_audible_limited_and_deterministic(tmp_path) -> None:
    chord = [(p, 0.0, 0.5) for p in (40, 47, 52, 56, 59, 64)]
    audio, _ = render(tmp_path, chord)
    again, _ = render(tmp_path, chord, "b")
    assert float(np.sqrt(np.mean(audio**2))) > 0.01
    assert float(np.abs(audio).max()) <= 0.91
    assert np.array_equal(audio, again)


def test_onset_is_not_played_at_half_speed(tmp_path) -> None:
    # FluidSynth writes stereo; reading it as mono doubles every time.
    audio, rate = render(tmp_path, [(40, 0.25, 0.5)])
    loud = np.nonzero(np.abs(audio) > 0.03)[0]
    assert abs(loud[0] / rate - 0.25) < 0.05
    assert len(audio) / rate < 1.3
