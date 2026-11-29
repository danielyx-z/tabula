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

# (suffix, intervals above the root).  Order is the tie-break: simpler first.
TEMPLATES: tuple[tuple[str, frozenset[int]], ...] = (
    ("", frozenset({0, 4, 7})),
    ("m", frozenset({0, 3, 7})),
    ("5", frozenset({0, 7})),
    ("7", frozenset({0, 4, 7, 10})),
    ("maj7", frozenset({0, 4, 7, 11})),
    ("m7", frozenset({0, 3, 7, 10})),
    ("sus4", frozenset({0, 5, 7})),
    ("sus2", frozenset({0, 2, 7})),
    ("dim", frozenset({0, 3, 6})),
    ("aug", frozenset({0, 4, 8})),
    ("6", frozenset({0, 4, 7, 9})),
    ("m6", frozenset({0, 3, 7, 9})),
    ("add9", frozenset({0, 2, 4, 7})),
)

MIN_COVERAGE = 0.72   # share of the window's weight the chord must explain
MIN_PITCH_CLASSES = 2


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
            pcs = {(root + i) % 12 for i in intervals}
            covered = sum(w for pc, w in weights.items() if pc in pcs)
            coverage = covered / total
            if coverage < MIN_COVERAGE:
                continue
            present = sum(1 for pc in pcs if pc in weights)
            if present < min(len(pcs), 3) and len(pcs) > 2:
                continue  # a triad with only two of its tones is a guess
            if present < 2:
                continue
            missing = len(pcs) - present
            score = (
                coverage
                - 0.10 * missing
                + (0.12 if root == bass_pc else 0.0)
                - 0.012 * order
                - 0.02 * max(0, len(pcs) - 3)
            )
            if best is None or score > best[0]:
                best = (score, root, suffix, bass_pc)
    if best is None:
        return None
    _, root, suffix, bass = best
    label = NAMES[root] + suffix
    if bass != root and bass in {(root + i) % 12 for i in dict(TEMPLATES)[suffix]}:
        label += "/" + NAMES[bass]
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
