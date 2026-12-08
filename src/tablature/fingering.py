"""Playable fingering: the T5 chooses among the positions a hand can reach.

One dynamic program over the whole piece.  Each onset gets a set of *shapes*
(ways to finger it); a shape is only generated if a hand can hold it.  The path
through them is scored by the model's preference for each position plus the
cost of moving the hand there in the time available.

Pitch is never changed.  When a chord cannot be held, its least important note
is dropped.  When no ordinary fingering holds a chord of up to three notes (or reaches a
very high note), the melody note may be played as an artificial harmonic:
fretted an octave lower and touched twelve frets up (``harmonic=True``).

Frets are capo-relative; string 1 is the lowest.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

from core.fretboard import STANDARD, positions

MAX_FRET = 19
MODEL_WEIGHT = 0.5                 # how loudly the T5 speaks against hand movement
SPAN_COST = (0.0, 0.3, 1.5, 3.0)   # cost of a chord reaching 0..3 frets
HARMONIC_COST = 4.0
FRET_COST = 0.08                   # mild pull towards the nut
UNKNOWN_COST = 2.0                 # a position the model was not asked about
MAX_SHAPES = 32                    # per onset
MAX_STATES = 48                    # kept in the dynamic program


def reach(position: int) -> int:
    """Frets a hand covers from ``position``: wider where frets are narrower."""
    return 2 if position <= 7 else 3


@dataclass(frozen=True)
class Shape:
    places: tuple[tuple[int, int, int, bool], ...]  # (note index, s, f, harmonic)
    dropped: tuple[int, ...]
    low: int        # lowest fretted fret, 0 if nothing is fretted
    high: int
    cost: float


def _options(pitch: int, capo: int) -> list[tuple[int, int, bool]]:
    plain = [(s, f, False) for s, f in positions(pitch, STANDARD, MAX_FRET, capo)]
    harmonic = [
        (s, f, True)
        for s, f in positions(pitch - 12, STANDARD, 12, capo)
        if f > 0
    ]
    return plain + harmonic


def _holdable(places) -> tuple[int, int] | None:
    """(low, high) fretted frets if one hand can hold ``places``, else None."""
    fretted = [(s, f) for _, s, f, _ in places if f > 0]
    if not fretted:
        return 0, 0
    low = min(f for _, f in fretted)
    high = max(f for _, f in fretted)
    if high - low > reach(low):
        return None
    if len(fretted) > 4:
        # Only a barre across the lowest fret frees enough fingers, and it
        # cannot pass over a string that is meant to ring open.
        barred = [s for s, f in fretted if f == low]
        if len(fretted) - len(barred) + 1 > 4:
            return None
        if any(f == 0 and min(barred) < s < max(barred) for _, s, f, _ in places):
            return None
    return low, high


def _drop_cost(index: int, onset: list[int], notes) -> float:
    """What the music loses without this note: melody, then bass, matter most."""
    pitches = [notes[i].pitch for i in onset]
    pitch = notes[index].pitch
    if pitch == max(pitches):
        return 100.0
    if pitch == min(pitches):
        return 30.0
    return 12.0 if sum(p % 12 == pitch % 12 for p in pitches) > 1 else 16.0


def _shapes(onset: list[int], notes, capo: int, prefs) -> list[Shape]:
    top = max(notes[i].pitch for i in onset)

    def note_cost(i: int, s: int, f: int, harmonic: bool) -> float:
        cost = FRET_COST * f
        if harmonic:
            return cost + HARMONIC_COST + UNKNOWN_COST
        if prefs is None:
            return cost
        return cost + MODEL_WEIGHT * min(prefs[i].get((s, f), UNKNOWN_COST * 4), 8.0)

    def options(harmonics: bool) -> dict:
        return {
            i: sorted(
                (note_cost(i, s, f, h), s, f, h)
                for s, f, h in _options(notes[i].pitch, capo)
                # The picking hand makes the harmonic: melody note only.
                if not h or (harmonics and notes[i].pitch == top and len(onset) <= 3)
            )
            for i in onset
        }

    choices = options(False)
    found: list[Shape] = []

    def search(keep: list[int], dropped: tuple[int, ...]) -> None:
        penalty = sum(_drop_cost(i, onset, notes) for i in dropped)

        def place(k: int, places: tuple, strings: frozenset, cost: float) -> None:
            if k == len(keep):
                held = _holdable(places)
                if held:
                    low, high = held
                    found.append(
                        Shape(places, dropped, low, high,
                              cost + penalty + SPAN_COST[high - low])
                    )
                return
            i = keep[k]
            for note, s, f, harmonic in choices[i]:
                if s not in strings:
                    place(k + 1, places + ((i, s, f, harmonic),),
                          strings | {s}, cost + note)

        place(0, (), frozenset(), 0.0)

    # Every one-note drop competes with the full chord.  Larger drops are tried
    # only until some shape keeps the melody note.
    search(onset, ())
    if not found:  # no ordinary fingering holds it: try a harmonic on top
        choices = options(True)
        search(onset, ())
    if len(onset) > 1:
        for i in onset:
            search([j for j in onset if j != i], (i,))
    melody = max(onset, key=lambda i: notes[i].pitch)
    rest = [i for i in onset if i != melody]
    for count in range(2, len(onset)):
        if any(melody not in shape.dropped for shape in found):
            break
        for gone in combinations(rest, count):
            search([i for i in onset if i not in gone], gone)
    if not found:  # a pitch outside the instrument
        found.append(Shape((), tuple(onset), 0, 0,
                           sum(_drop_cost(i, onset, notes) for i in onset)))
    return sorted(found, key=lambda shape: shape.cost)[:MAX_SHAPES]


def _move(position: int | None, shape: Shape, seconds: float) -> tuple[int | None, float]:
    """New hand position for ``shape`` and the cost of getting there."""
    if shape.low == 0:
        return position, 0.0
    if position is None:
        return shape.low, 0.0
    # Stay if the shape is already under the fingers, else move the least.
    nearest = min(max(position, shape.high - reach(shape.low)), shape.low)
    shift = abs(nearest - position)
    if shift == 0:
        return position, 0.0
    hurry = min(max(0.35 / max(seconds, 0.01), 0.5), 4.0)
    return nearest, (2.0 + 1.2 * shift) * hurry


def solve(notes, capo: int = 0, prefs=None, seconds=None) -> tuple[list[dict], list[dict], float]:
    """Finger ``notes`` (objects with ``t``, ``dur``, ``pitch``).

    ``prefs[i]`` maps (string, fret) to the model's negative log probability for
    note ``i``.  ``seconds`` converts a tick to seconds (default: 120 BPM).
    Returns (fingered notes, dropped notes, total cost).
    """
    seconds = seconds or (lambda tick: tick / 1920.0)
    onsets: dict[int, list[int]] = {}
    for i, note in enumerate(notes):
        onsets.setdefault(note.t, []).append(i)
    ticks = sorted(onsets)

    # state: (total cost, hand position, shape, previous state)
    states: list[tuple] = [(0.0, None, None, None)]
    previous_time = -10.0
    for tick in ticks:
        now = seconds(tick)
        gap, previous_time = now - previous_time, now
        best: dict[tuple[int, int | None], tuple] = {}
        for index, shape in enumerate(_shapes(onsets[tick], notes, capo, prefs)):
            for state in states:
                position, moving = _move(state[1], shape, gap)
                total = state[0] + shape.cost + moving
                key = (index, position)
                if key not in best or total < best[key][0]:
                    best[key] = (total, position, shape, state)
        states = sorted(best.values(), key=lambda s: s[0])[:MAX_STATES]

    path = []
    state = states[0]
    while state[2] is not None:
        path.append(state)
        state = state[3]

    out: list[dict] = []
    dropped: list[dict] = []
    ringing: list[dict] = []
    for _, position, shape, _ in reversed(path):
        dropped += [{"t": notes[i].t, "pitch": notes[i].pitch} for i in shape.dropped]
        if not shape.places:
            continue
        tick = notes[shape.places[0][0]].t
        strings = {s for _, s, _, _ in shape.places}
        still = []
        for held in ringing:
            if held["t"] + held["dur"] <= tick:
                continue
            outside = held["f"] > 0 and position is not None and not (
                position <= held["f"] <= position + reach(position)
            )
            if held["s"] in strings or outside:
                held["dur"] = tick - held["t"]  # the finger or string is needed
            else:
                still.append(held)
        ringing = still
        for i, s, f, harmonic in shape.places:
            note = {"t": notes[i].t, "dur": notes[i].dur, "pitch": notes[i].pitch,
                    "s": s, "f": f}
            if harmonic:
                note["harmonic"] = True
            out.append(note)
            ringing.append(note)
    out.sort(key=lambda n: (n["t"], n["s"]))
    return out, dropped, states[0][0]


def choose_capo(notes, capos, seconds=None) -> int:
    """The capo whose best fingering is cheapest (lower capo on near ties)."""
    return min(
        capos,
        key=lambda capo: solve(notes, capo, seconds=seconds)[2] * (1 + 0.01 * capo),
    )
