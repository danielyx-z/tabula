"""Fretboard geometry, alphaTex parsing, quantisation and chord grouping."""

from core.fretboard import STANDARD, format_tuning, parse_tuning, pitch_name, pitch_of, positions
from core.group import group_chords
from core.quantise import SHIFT_VOCAB, decompose_shift, quantise_notes
from core.schema import Note
from corpus.parse.alphatex import parse_body, parse_file


def durations(body):
    return [n.dur for n in parse_body(body, STANDARD, 24)[0]]


def test_tuning_and_positions() -> None:
    assert parse_tuning("E5 B4 G4 D4 A3 E3") == STANDARD
    assert parse_tuning("E5 B4 G4 D4 A3 D3")[0] == 38
    assert (pitch_of(1, 0, STANDARD), pitch_of(6, 12, STANDARD)) == (40, 76)
    assert positions(40, STANDARD, 24) == [(1, 0)]
    assert len(positions(64, STANDARD, 24)) == 6 and positions(30, STANDARD, 24) == []
    assert pitch_name(64) == "E4" and format_tuning(STANDARD) == "E4 B3 G3 D3 A2 E2"


def test_alphatex_durations() -> None:
    assert durations(":4 0.6 0.5 0.4 0.3 |") == [960] * 4
    assert durations(":8 0.6{d} 0.6 |")[0] == 720
    assert durations(":8 0.6{dd} 0.6 |")[0] == 840
    assert durations(":8 3.2{tu 3} 3.2{tu 3} 3.2{tu 3} |") == [320] * 3
    assert durations(":8 0.6{tu 5} 0.6 |")[0] == 384


def test_alphatex_notes_rests_and_flags() -> None:
    notes = parse_body(":4 (3.4{d} 3.5{d} 1.6{d}).4 0.1 |", STANDARD, 24)[0]
    assert notes[0].dur == 1440 and [n.pitch for n in notes] == [58, 62, 65, 40]
    notes, _, _, counts = parse_body(":4 12.1{nh} 0.1 |", STANDARD, 24)
    assert len(notes) == 1 and counts["harmonic"] == 1
    assert "bad_string" in parse_body(":4 0.9 0.1 |", STANDARD, 24)[2]
    assert "bad_fret" in parse_body(":4 30.1 0.1 |", STANDARD, 24)[2]
    assert parse_body(":16 r.4 0.6 |", STANDARD, 24)[0][0].t == 960
    full = ":4 0.6 0.6 0.6 0.6 | r | 0.6 0.6 0.6 0.6 | 0.6 0.6 0.6 0.6 |"
    notes, bars, _, _ = parse_body(full, STANDARD, 24)
    assert [round(b) for b in bars] == [3840] * 4 and notes[4].t == 7680


def test_alphatex_file_with_two_tracks() -> None:
    track = "\\track\n\\instrument {}\n\\tuning E5 B4 G4 D4 A3 E3\n\\frets 24\n:4 0.1 0.1 0.1 0.1 |\n"
    text = '\\title "Two"\n\\tempo 90\n.\n' + track.format(30) + track.format(34)
    first, second = parse_file(text, "x.tex", "x")
    assert (first.instrument, second.instrument, second.tempo, second.n_notes) == (30, 34, 90, 4)


def test_shift_decomposition() -> None:
    assert len(SHIFT_VOCAB) == 11 and decompose_shift(0) == []
    assert decompose_shift(640) == [480, 120, 40]
    for shift in range(20, 40_001, 20):
        parts = decompose_shift(shift)
        assert sum(parts) == shift and set(parts) <= set(SHIFT_VOCAB)


def test_quantise_pitch_only_chords() -> None:
    notes = [Note(20, 960, p, 0, 0) for p in (49, 56, 58, 49)] + [Note(25, 960, 60, 0, 0)]
    out = quantise_notes(notes)
    assert sorted(n.pitch for n in out) == [49, 56, 58, 60] and len({n.t for n in out}) == 1
    assert len(quantise_notes([Note(0, 960, 60, 1, 0), Note(0, 960, 64, 1, 5)])) == 1


def test_strum_collapses_to_one_onset() -> None:
    notes = [Note(560, 340, 56, 3, 6), Note(560, 400, 60, 4, 5), Note(580, 380, 63, 5, 4),
             Note(1300, 280, 68, 6, 4)]
    grouped, dropped = group_chords(notes, window=40)
    assert dropped == 0 and [n.t for n in grouped] == [560, 560, 560, 1300]
    assert grouped[2].t + grouped[2].dur == 960
