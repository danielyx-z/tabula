"""The fingering solver: playable shapes, exact pitch, model preference."""

from __future__ import annotations

import guitarpro as gp
import pretty_midi

from core.fretboard import STANDARD
from core.schema import Note
from tabfeatures.gp5 import build_gp5
from tablature.fingering import reach, solve
from tablature.render import render_tab


def chord(*pitches, t=0, dur=480):
    return [Note(t, dur, p, 0, 0) for p in pitches]


def sounding(note, capo=0):
    return STANDARD[note["s"] - 1] + capo + note["f"] + (12 if note.get("harmonic") else 0)


def span(notes):
    frets = [n["f"] for n in notes if n["f"] > 0]
    return (max(frets) - min(frets), min(frets)) if frets else (0, 1)


def test_pitch_is_exact_and_chords_are_holdable() -> None:
    notes = chord(43, 47, 50, 55, 59, 67) + chord(51, 58, 62, 63, 67, 70, t=960)
    for capo in (0, 1):
        final, dropped, _ = solve(notes, capo)
        assert all(sounding(n, capo) == n["pitch"] for n in final)
        assert len(final) + len(dropped) == len(notes)
        for tick in (0, 960):
            here = [n for n in final if n["t"] == tick]
            wide, low = span(here)
            assert wide <= reach(low)
            assert len({n["s"] for n in here}) == len(here)


def test_open_g_chord_is_kept_whole() -> None:
    final, dropped, _ = solve(chord(43, 47, 50, 55, 59, 67))
    assert not dropped
    assert [(n["s"], n["f"]) for n in final] == [(1, 3), (2, 2), (3, 0), (4, 0), (5, 0), (6, 3)]


def test_unholdable_chord_keeps_the_melody() -> None:
    notes = chord(41, 57, 60, 64, 70, 74)
    final, dropped, _ = solve(notes, 1)
    assert dropped
    assert 74 in {n["pitch"] for n in final}


def test_model_preference_picks_between_playable_positions() -> None:
    note = chord(64)  # open high E, or fret 5 on the B string
    assert [(n["s"], n["f"]) for n in solve(note)[0]] == [(6, 0)]
    prefs = [{(6, 0): 6.0, (5, 5): 0.1}]
    assert [(n["s"], n["f"]) for n in solve(note, prefs=prefs)[0]] == [(5, 5)]


def test_line_stays_in_one_hand_position() -> None:
    notes = [Note(i * 240, 240, p, 0, 0) for i, p in enumerate([69, 71, 72, 71, 69, 71, 72])]
    frets = [n["f"] for n in solve(notes)[0]]
    assert max(frets) - min(frets) <= 3


def test_far_melody_note_becomes_an_artificial_harmonic(tmp_path) -> None:
    # F2 held at fret 1 with a high F5 on top: no hand spans that, but F4
    # fretted next to the bass and touched twelve frets up sounds the same.
    notes = chord(41, 77)
    final, dropped, _ = solve(notes)
    top = max(final, key=lambda n: n["pitch"])
    assert not dropped
    assert top["harmonic"] and sounding(top) == 77
    assert "E4|" in render_tab([Note(n["t"], n["dur"], n["pitch"], n["s"], n["f"]) for n in final])

    midi = pretty_midi.PrettyMIDI(initial_tempo=120)
    midi.write(str(tmp_path / "t.mid"))
    info = build_gp5(final, tmp_path / "t.mid", tmp_path / "t.gp5")
    assert info["skipped"] == 0
    written = [
        n for m in gp.parse(str(tmp_path / "t.gp5")).tracks[0].measures
        for b in m.voices[0].beats for n in b.notes
    ]
    assert sum(isinstance(n.effect.harmonic, gp.ArtificialHarmonic) for n in written) == 1
