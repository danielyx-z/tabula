"""Chord names for the score: one label per half bar, from the notes played.

This is a labelling aid, not harmonic analysis.  For each window (two beats,
or a whole bar in 3/x and shorter metres) the pitch classes are weighted by
duration, the lowest note counts extra, and the best-fitting chord template
wins.  A window is left unlabelled when nothing fits well, and a label that is
the same as the previous one is not repeated.
"""

from __future__ import annotations

from typing import Iterable

PPQ = 960
NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

# (suffix, intervals above the root).  Deliberately small: major, minor and the
# three common sevenths.  Sus/dim/aug/add9/6ths/power chords read as noise on a
# transcription (an added melody note makes "Fsus2" out of an F chord), so they
# are not offered.  Order is the tie-break: simpler first.
TEMPLATES: tuple[tuple[str, frozenset[int]], ...] = (
    ("", frozenset({0, 4, 7})),
    ("m", frozenset({0, 3, 7})),
    ("7", frozenset({0, 4, 7, 10})),
    ("maj7", frozenset({0, 4, 7, 11})),
    ("m7", frozenset({0, 3, 7, 10})),
)

MIN_COVERAGE = 0.75   # share of the window's weight the chord must explain
MIN_PITCH_CLASSES = 3
MIN_TONE_SHARE = 0.06   # every chord tone must carry at least this much weight
MIN_SEVENTH_SHARE = 0.14  # a seventh must be clearly played to name a 7th chord
# Slash chords only for the two ordinary inversions (bass on the 3rd or 5th).
INVERSION_INTERVALS = frozenset({3, 4, 7})


def name_chord(notes: Iterable[tuple[int, int]]) -> str | None:
    """Best chord name for ``(pitch, weight)`` pairs, or ``None``."""
    weights: dict[int, float] = {}
    bass_pitch = None
    for pitch, weight in notes:
        pc = pitch % 12
        weights[pc] = weights.get(pc, 0.0) + max(1.0, float(weight))
        if bass_pitch is None or pitch < bass_pitch:
            bass_pitch = pitch
    if len(weights) < MIN_PITCH_CLASSES or bass_pitch is None:
        return None
    bass_pc = bass_pitch % 12
    weights[bass_pc] += 0.5 * sum(weights.values()) / len(weights)
    total = sum(weights.values())

    best = None
    for root in range(12):
        for order, (suffix, intervals) in enumerate(TEMPLATES):
            pcs = {(root + i) % 12: i for i in intervals}
            covered = sum(w for pc, w in weights.items() if pc in pcs)
            if covered / total < MIN_COVERAGE:
                continue
            # Every tone of the chord has to be there, and the seventh (if
            # any) clearly: otherwise the plain triad is the honest name.
            shares = {pc: weights.get(pc, 0.0) / total for pc in pcs}
            if any(share < MIN_TONE_SHARE for share in shares.values()):
                continue
            seventh = [pc for pc, i in pcs.items() if i in (10, 11)]
            if seventh and shares[seventh[0]] < MIN_SEVENTH_SHARE:
                continue
            score = (
                covered / total
                + (0.12 if root == bass_pc else 0.0)
                - 0.02 * order
            )
            if best is None or score > best[0]:
                best = (score, root, suffix)
    if best is None:
        return None
    _, root, suffix = best
    label = NAMES[root] + suffix
    interval = (bass_pc - root) % 12
    if bass_pc != root and interval in INVERSION_INTERVALS and interval in dict(TEMPLATES)[suffix]:
        label += "/" + NAMES[bass_pc]
    return label


def window_length(numerator: int, denominator: int) -> int:
    """Chord-window size in ticks: two beats, or a whole short bar."""
    beat = int(4 * PPQ / denominator)
    bar = beat * numerator
    return bar if numerator <= 3 else beat * 2


def chord_labels(
    records: list[dict],
    plan: list[tuple[int, int, int, int]],
) -> dict[int, list[tuple[int, str]]]:
    """``{measure_index: [(offset_ticks_in_measure, name), ...]}``.

    ``records`` need ``t``, ``dur`` and ``pitch``; dead notes are ignored.
    ``plan`` is the ``(start, length, numerator, denominator)`` measure plan
    on the same tick scale as the records.
    """
    pitched = [r for r in records if r.get("kind", "note") != "dead"]
    out: dict[int, list[tuple[int, str]]] = {}
    previous: str | None = None
    for index, (start, length, numerator, denominator) in enumerate(plan):
        win = max(1, window_length(numerator, denominator))
        offset = 0
        while offset < length:
            lo, hi = start + offset, min(start + offset + win, start + length)
            sounding = []
            for r in pitched:
                a, b = r["t"], r["t"] + r["dur"]
                if a >= hi or b <= lo:
                    continue
                # Only notes *struck* in the window define it; a long ring
                # from the previous window must not relabel this one.
                if a < lo:
                    continue
                sounding.append((int(r["pitch"]), min(b, hi) - max(a, lo)))
            name = name_chord(sounding)
            if name and name != previous:
                out.setdefault(index, []).append((offset, name))
                previous = name
            offset += win
    return out
