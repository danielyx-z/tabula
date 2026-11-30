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
MUTED_MAX_LENGTH = 0.09   # a dead note is a thump, not a held note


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


def remove_notes(pm, removed) -> int:
    """Drop notes the tab no longer plays (dead-note and noise conversions).

    ``removed`` items are ``{"t": tick, "s": string, "pitch": pitch}``.  The
    pitched note a dead note came from is still in ``final.mid``; left in, a
    dead hit sounded as a pitched note (or, inside a chord, as part of it).
    """
    count = 0
    for item in removed:
        at = float(pm.tick_to_time(int(round(int(item["t"]) * pm.resolution / PPQ))))
        name = f"string {int(item['s'])}"
        for inst in pm.instruments:
            if inst.is_drum or inst.name != name:
                continue
            for note in inst.notes:
                if note.pitch == int(item["pitch"]) and abs(note.start - at) < 0.01:
                    inst.notes.remove(note)
                    count += 1
                    break
    return count


def add_dead_notes(pm, dead_notes, capo: int = 0) -> int:
    """Add each dead note as one short muted-guitar hit on its own string.

    One hit per onset, however many dead entries share it, and never longer
    than ``MUTED_MAX_LENGTH``: a held muted note rings as a pitch.
    """
    import pretty_midi

    inst = pretty_midi.Instrument(program=MUTED_PROGRAM, name="dead notes")
    seen: set[int] = set()
    for item in sorted(dead_notes, key=lambda d: (int(d["t"]), int(d.get("s", 1)))):
        string = int(item.get("s", 1))
        if not 1 <= string <= len(STANDARD) or int(item["t"]) in seen:
            continue
        seen.add(int(item["t"]))
        start = float(pm.tick_to_time(int(round(int(item["t"]) * pm.resolution / PPQ))))
        inst.notes.append(
            pretty_midi.Note(
                velocity=MUTED_VELOCITY,
                pitch=STANDARD[string - 1] + int(capo),
                start=start,
                end=start + MUTED_MAX_LENGTH,
            )
        )
    if inst.notes:
        pm.instruments.append(inst)
    return len(inst.notes)
