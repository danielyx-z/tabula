"""Chord labels stay to the common vocabulary."""

from __future__ import annotations

from tabfeatures.chords import name_chord


def _notes(*pitches: int):
    return [(p, 480) for p in pitches]


def test_plain_triads_and_common_sevenths() -> None:
    assert name_chord(_notes(48, 52, 55)) == "C"
    assert name_chord(_notes(45, 52, 57, 60, 64)) == "Am"
    assert name_chord(_notes(43, 47, 50, 53)) == "G7"
    assert name_chord(_notes(41, 48, 52, 57)) == "Fmaj7"
    assert name_chord(_notes(45, 55, 60, 64)) == "Am7"


def test_niche_chords_are_not_offered() -> None:
    # An added ninth or a suspended fourth is named as the plain chord or not at all.
    for pitches in ((48, 52, 55, 62), (48, 53, 55), (48, 50, 55), (48, 51, 54), (48, 52, 56)):
        name = name_chord(_notes(*pitches))
        assert name is None or not any(
            tag in name for tag in ("sus", "dim", "aug", "add", "6", "5")
        ), (pitches, name)


def test_a_seventh_needs_to_be_clearly_played() -> None:
    # One short passing B over a C triad is not Cmaj7.
    notes = [(48, 960), (52, 960), (55, 960), (59, 60)]
    assert name_chord(notes) == "C"


def test_inversions_only_name_a_third_or_fifth_in_the_bass() -> None:
    assert name_chord(_notes(52, 55, 60)) == "C/E"
    assert name_chord(_notes(55, 60, 64)) == "C/G"
