"""Make the rendered MIDI sound like the tab.

The tab carries things the plain note list does not: a downstroke arrow on a
chord, and dead (muted) notes.  The player's MIDI audio is rendered from the
note list, so without this it would play every chord as a block and leave the
muted hits out.  Both are applied here to a copy of the MIDI used only for
rendering; the downloadable MIDI is untouched.
"""

from __future__ import annotations

from core.fretboard import STANDARD

PPQ = 960
DOWNSTROKE_GAP = 0.022    # seconds between neighbouring strings
DOWNSTROKE_MAX = 0.09     # a whole strum never lasts longer than this
MUTED_PROGRAM = 28        # GM muted electric guitar: a damped chug
MUTED_VELOCITY = 95


def stagger_downstrokes(pm, ticks, gap: float = DOWNSTROKE_GAP) -> int:
    """Spread each marked chord low string to high string.

    The lowest note keeps its onset (a downstroke starts on the bass string);
    every following string comes ``gap`` later, up to ``DOWNSTROKE_MAX`` in
    total.  Note ends are left alone, so ringing lengths do not change.
    Returns the number of chords changed.
    """
    changed = 0
    for tick in ticks:
        at = float(pm.tick_to_time(int(round(int(tick) * pm.resolution / PPQ))))
        chord = [
            note
            for inst in pm.instruments
            if not inst.is_drum
            for note in inst.notes
            if abs(note.start - at) < 0.003
        ]
        if len(chord) < 3:
            continue
        chord.sort(key=lambda note: note.pitch)
        step = min(gap, DOWNSTROKE_MAX / (len(chord) - 1))
        for index, note in enumerate(chord):
            note.start = at + index * step
            note.end = max(note.end, note.start + 0.02)
        changed += 1
    return changed


def add_dead_notes(pm, dead_notes, capo: int = 0) -> int:
    """Add each dead note as a short muted-guitar hit on its own string."""
    import pretty_midi

    inst = pretty_midi.Instrument(program=MUTED_PROGRAM, name="dead notes")
    for item in dead_notes:
        string = int(item.get("s", 1))
        if not 1 <= string <= len(STANDARD):
            continue
        start = float(pm.tick_to_time(int(round(int(item["t"]) * pm.resolution / PPQ))))
        length = max(1, int(item.get("dur", 1)))
        end = float(
            pm.tick_to_time(int(round((int(item["t"]) + length) * pm.resolution / PPQ)))
        )
        inst.notes.append(
            pretty_midi.Note(
                velocity=MUTED_VELOCITY,
                pitch=STANDARD[string - 1] + int(capo),
                start=start,
                end=max(end, start + 0.05),
            )
        )
    if inst.notes:
        pm.instruments.append(inst)
    return len(inst.notes)
