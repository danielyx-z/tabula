"""Place dead notes on strings without disturbing the existing fingering."""

from __future__ import annotations

from typing import Any


def trim_notes_for_dead(
    notes: list[dict[str, Any]],
    dead_notes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Shorten pitched notes that are ringing when a dead note is struck.

    A dead note on a string mutes that string.  Without trimming, the GP5 file
    would contain a sustained tie and a dead note on the same string at the same
    time, which is not a valid single-string performance.  ``final.json`` on
    disk is never touched; only the in-memory records are adjusted.
    """
    by_string: dict[int, list[int]] = {}
    for dead in dead_notes:
        string = int(dead["s"])
        by_string.setdefault(string, []).append(int(dead["t"]))
    for string in by_string:
        by_string[string].sort()

    for note in notes:
        if note.get("_drop"):
            continue
        string = int(note["s"])
        start = int(note["t"])
        end = start + max(0, int(note.get("dur", 0)))
        for dead_tick in by_string.get(string, []):
            if dead_tick <= start:
                continue
            if dead_tick >= end:
                break
            note["dur"] = max(1, dead_tick - start)
            break
    return notes


def merge_dead_notes(
    *groups: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge dead-note groups, keeping the highest-confidence entry per slot."""
    def priority(note: dict[str, Any]) -> tuple[int, float]:
        # A body-percussion marker is more specific than a plain dead note;
        # keep its staccato dot when two detectors hit the same slot.
        kind_priority = 1 if note.get("kind") == "body_percussion" else 0
        return kind_priority, float(note.get("confidence", 0.0) or 0.0)

    merged: dict[tuple[int, int], dict[str, Any]] = {}
    for group in groups:
        for note in group:
            key = (int(note["t"]), int(note["s"]))
            previous = merged.get(key)
            if previous is None or priority(note) > priority(previous):
                merged[key] = note

    # A muted chord is one percussive event: keep the lowest string for each
    # onset so the tab shows a single x.
    by_tick: dict[int, dict[str, Any]] = {}
    for note in merged.values():
        tick = int(note["t"])
        previous = by_tick.get(tick)
        if previous is None or int(note["s"]) < int(previous["s"]):
            by_tick[tick] = note
    return [by_tick[tick] for tick in sorted(by_tick)]
