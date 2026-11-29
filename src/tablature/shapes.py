"""Common guitar chord shapes used as fingering attractors.

The tablature model only sees pitches; many of them can be played in several
places on the neck.  Given a free choice, a guitarist usually reaches for a
shape they already know (an open chord, or a movable barre shape) instead of
inventing a custom fingering.  This module is a small, hand-curated library of
those shapes.

String numbering is the project convention: string 1 is the thickest (low E)
and string 6 the thinnest (high E).  Fret numbers are *capo-relative* -- the
same convention as :mod:`core.fretboard.positions` and
:mod:`tablature.playability`.  ``None`` means the string is not played.

Only shapes that can actually be reached are useful here; a shape never needs
to be a full six-note chord.  The optimiser rewards a voicing that is a subset
of one of these shapes, which covers both full chords and arpeggiated
fragments.
"""

from __future__ import annotations

from dataclasses import dataclass

from core.fretboard import STANDARD

# Canonical string order: (1 low E, 2 A, 3 D, 4 G, 5 B, 6 high E).
OPEN_SHAPES: dict[str, tuple[int | None, ...]] = {
    "C":    (None, 3, 2, 0, 1, 0),
    "Cmaj7": (None, 3, 2, 0, 0, 0),
    "C7":   (None, 3, 2, 3, 1, 0),
    "D":    (None, None, 0, 2, 3, 2),
    "Dmaj7": (None, None, 0, 2, 2, 2),
    "D7":   (None, None, 0, 2, 1, 2),
    "Dm":   (None, None, 0, 2, 3, 1),
    "Dm7":  (None, None, 0, 2, 1, 1),
    "E":    (0, 2, 2, 1, 0, 0),
    "Emaj7": (0, 2, 1, 1, 0, 0),
    "E7":   (0, 2, 0, 1, 0, 0),
    "Em":   (0, 2, 2, 0, 0, 0),
    "Em7":  (0, 2, 0, 0, 0, 0),
    "F":    (1, 3, 3, 2, 1, 1),
    "Fmaj7": (None, None, 3, 2, 1, 0),
    "F7":   (1, 3, 1, 2, 1, 1),
    "Fm":   (1, 3, 3, 1, 1, 1),
    "G":    (3, 2, 0, 0, 0, 3),
    "Gmaj7": (3, 2, 0, 0, 0, 2),
    "G7":   (3, 2, 0, 0, 0, 1),
    "A":    (None, 0, 2, 2, 2, 0),
    "Amaj7": (None, 0, 2, 1, 2, 0),
    "A7":   (None, 0, 2, 0, 2, 0),
    "Am":   (None, 0, 2, 2, 1, 0),
    "Am7":  (None, 0, 2, 0, 1, 0),
    "B":    (None, 2, 4, 4, 4, 2),
    "B7":   (None, 2, 1, 2, 0, 2),
    "Bm":   (None, 2, 4, 4, 3, 2),
    "Bm7":  (None, 2, 4, 2, 3, 2),
}

# Movable barre shapes.  Values are offsets from the barre fret; adding the
# barre fret to every entry gives the actual capo-relative shape.  These are
# generated at a range of positions below.
_MOVABLE_SHAPES: dict[str, tuple[int | None, ...]] = {
    "E-shape major": (0, 2, 2, 1, 0, 0),
    "E-shape minor": (0, 2, 2, 0, 0, 0),
    "E-shape 7": (0, 2, 0, 1, 0, 0),
    "A-shape major": (None, 0, 2, 2, 2, 0),
    "A-shape minor": (None, 0, 2, 2, 1, 0),
    "A-shape 7": (None, 0, 2, 0, 2, 0),
}

MAX_BARRE_FRET = 9


@dataclass(frozen=True, slots=True)
class Shape:
    """One playable chord shape."""

    name: str
    positions: frozenset[tuple[int, int]]  # (string, capo-relative fret)
    open_strings: int
    max_fret: int


def _shape_from_frets(
    name: str, frets: tuple[int | None, ...]
) -> Shape | None:
    positions = {
        (s, int(fret))
        for s, fret in enumerate(frets, start=1)
        if fret is not None
    }
    if not positions:
        return None
    return Shape(
        name=name,
        positions=frozenset(positions),
        open_strings=sum(1 for _, f in positions if f == 0),
        max_fret=max(f for _, f in positions),
    )


def _all_shapes() -> tuple[Shape, ...]:
    shapes: list[Shape] = []
    seen: set[frozenset[tuple[int, int]]] = set()

    def add(name: str, frets: tuple[int | None, ...]) -> None:
        shape = _shape_from_frets(name, frets)
        if shape is None or shape.positions in seen:
            return
        seen.add(shape.positions)
        shapes.append(shape)

    for name, frets in OPEN_SHAPES.items():
        add(name, frets)
    for name, offsets in _MOVABLE_SHAPES.items():
        for barre in range(0, MAX_BARRE_FRET + 1):
            frets = tuple(
                None if offset is None else offset + barre
                for offset in offsets
            )
            add(f"{name} @ {barre}", frets)
    return tuple(shapes)


SHAPES: tuple[Shape, ...] = _all_shapes()


def shape_pitch_classes(shape: Shape, tuning: tuple[int, ...] = STANDARD) -> frozenset[int]:
    """Pitch classes the shape sounds, *without* the capo offset."""
    return frozenset((tuning[s - 1] + f) % 12 for s, f in shape.positions)


def choose_shapes(
    notes: list,
    tuning: tuple[int, ...] = STANDARD,
    capo: int = 0,
    limit: int = 3,
    min_coverage: float = 0.25,
) -> list[Shape]:
    """Pick the chord shapes that best explain the notes of one measure.

    ``notes`` only needs ``pitch`` and ``dur`` attributes (or mapping keys).
    Coverage is duration-weighted and uses pitch classes, so an octave
    displacement or an added melodic tone does not hide the underlying chord.
    A shape must explain at least two distinct pitch classes in the measure.
    """
    if not notes:
        return []

    weights: dict[int, float] = {}
    for note in notes:
        pitch = note["pitch"] if isinstance(note, dict) else note.pitch
        dur = note["dur"] if isinstance(note, dict) else note.dur
        pc = (int(pitch) - capo) % 12
        weights[pc] = weights.get(pc, 0.0) + max(1.0, float(dur))

    total = sum(weights.values())
    if total <= 0:
        return []

    scored: list[tuple[float, int, int, Shape]] = []
    for shape in SHAPES:
        pcs = shape_pitch_classes(shape, tuning)
        present = [pc for pc in weights if pc in pcs]
        if len(present) < 2:
            continue
        coverage = sum(weights[pc] for pc in present) / total
        if coverage < min_coverage:
            continue
        # Prefer open shapes and low positions when coverage ties.
        scored.append((coverage, len(present), shape.open_strings, shape))

    scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    return [shape for _, _, _, shape in scored[:limit]]
