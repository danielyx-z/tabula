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


def _records(*attacks):
    """attacks: (tick, [pitches]) -> note records of 480 ticks each."""
    return [
        {"t": tick, "dur": 480, "pitch": pitch}
        for tick, pitches in attacks
        for pitch in pitches
    ]


PLAN = [(0, 3840, 4, 4), (3840, 3840, 4, 4)]


def test_label_goes_on_the_earliest_attack_of_the_chord() -> None:
    from tabfeatures.chords import chord_labels

    # C arpeggio over three attacks, then the same notes again.
    records = _records((480, [48, 52]), (960, [55]), (1440, [60]), (2400, [48, 52, 55]))
    labels = chord_labels(records, PLAN)
    assert labels == {0: [(480, "C")]}          # once, on the first attack


def test_a_single_block_chord_is_not_labelled() -> None:
    from tabfeatures.chords import chord_labels

    # One attack proves nothing about the harmony: no label.
    assert chord_labels(_records((960, [48, 52, 55])), PLAN) == {}


def test_a_repeated_chord_is_labelled_once() -> None:
    from tabfeatures.chords import chord_labels

    records = _records(
        (0, [48, 52]), (480, [55]),                # C
        (1920, [48, 52]), (2400, [55]),            # C again
        (3840, [57, 60]), (4320, [64]),            # Am
    )
    labels = chord_labels(records, PLAN)
    names = [name for entries in labels.values() for _, name in entries]
    assert names == ["C", "Am"]


def test_a_new_chord_root_starts_a_new_segment() -> None:
    from tabfeatures.chords import chord_labels

    records = _records(
        (0, [43, 47]), (480, [50]),                # G
        (3840, [41, 45]), (4320, [48]),            # F, a bar later
    )
    names = [n for v in chord_labels(records, PLAN).values() for _, n in v]
    assert names == ["G", "F"]
