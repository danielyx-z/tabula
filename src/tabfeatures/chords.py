"""Chord names for the score: one label per half bar, from the notes played.

This is a labelling aid, not harmonic analysis.  Attacks are grouped into
segments that still make one chord; the pitch classes are weighted by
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


def _root(name: str) -> str:
    return name[:2] if name[1:2] in ("#", "b") else name[:1]


def _weighted(notes: list[tuple[int, int]]) -> list[tuple[int, int]]:
    # A held note counts for at most one beat, so a long bass note does not
    # outvote the arpeggio above it.
    return [(pitch, min(dur, PPQ)) for pitch, dur in notes]


MIN_ATTACKS = 2        # a chord needs at least two separate attacks as evidence


def chord_labels(
    records: list[dict],
    plan: list[tuple[int, int, int, int]],
) -> dict[int, list[tuple[int, str]]]:
    """``{measure_index: [(offset_ticks_in_measure, name), ...]}``.

    The score is read attack by attack.  A segment starts at an attack and
    keeps absorbing the next attacks for as long as the notes so far still make
    one chord with the same root (at most one bar long); it is labelled only if
    it holds at least ``MIN_ATTACKS`` separate attacks, and the label goes on
    its *earliest* attack.  A label is not repeated when the next segment has
    the same name.  That puts "B" where the B notes first appear, and leaves a
    single block chord, which proves nothing about the harmony, unlabelled.

    ``records`` need ``t``, ``dur`` and ``pitch``; dead notes are ignored.
    ``plan`` is the ``(start, length, numerator, denominator)`` measure plan
    on the same tick scale as the records.
    """
    pitched = [r for r in records if r.get("kind", "note") != "dead"]
    attacks: dict[int, list[tuple[int, int]]] = {}
    for r in pitched:
        attacks.setdefault(int(r["t"]), []).append((int(r["pitch"]), int(r["dur"])))
    ticks = sorted(attacks)
    starts = [entry[0] for entry in plan]

    def bar_length(tick: int) -> int:
        from bisect import bisect_right

        index = max(0, min(bisect_right(starts, tick) - 1, len(plan) - 1))
        return int(plan[index][1]) if plan else 4 * PPQ

    labels: list[tuple[int, str]] = []
    i = 0
    while i < len(ticks):
        limit = bar_length(ticks[i])
        notes = list(attacks[ticks[i]])
        segment = [ticks[i]]
        name = None
        j = i + 1
        while j < len(ticks) and ticks[j] - ticks[i] < limit:
            trial = notes + attacks[ticks[j]]
            trial_name = name_chord(_weighted(trial))
            if trial_name is None:
                break
            if name is not None and _root(trial_name) != _root(name):
                break
            notes, name = trial, trial_name
            segment.append(ticks[j])
            j += 1
        if len(segment) >= MIN_ATTACKS and name is not None:
            labels.append((segment[0], name))
            i = j
        else:
            i += 1

    out: dict[int, list[tuple[int, str]]] = {}
    previous: str | None = None
    from bisect import bisect_right

    for tick, name in labels:
        if name == previous:
            continue
        previous = name
        index = max(0, min(bisect_right(starts, tick) - 1, len(plan) - 1))
        out.setdefault(index, []).append((tick - starts[index], name))
    return out
