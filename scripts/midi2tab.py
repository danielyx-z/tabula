#!/usr/bin/env python3
"""MIDI -> playable tablature.

    python scripts/midi2tab.py song.mid --checkpoint <dir> --out-dir out/song

The input MIDI is ground truth for pitch and time.  The T5 says how it would
finger each note and ``tablature.fingering`` picks the best path a hand can
play.  Writes ``final.json``, ``final.mid``, ``final_tab.txt`` and
``report.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import pretty_midi
import torch
from transformers import T5ForConditionalGeneration

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from core.fretboard import STANDARD  # noqa: E402
from core.quantise import quantise_notes, ticks_to_seconds  # noqa: E402
from core.schema import Note  # noqa: E402
from corpus.parse.midi import parse_midi  # noqa: E402
from model.score import score_positions  # noqa: E402
from tablature.fingering import choose_capo, solve  # noqa: E402
from tablature.render import render_tab  # noqa: E402
from tablature.tokenizer import Vocab  # noqa: E402


def write_tab_midi(
    path: Path,
    notes: list[dict],
    bpm: float = 120.0,
    ppq: int = 960,
    source_midi_path: Path | None = None,
    tempo_changes: list[tuple[float, float]] | None = None,
) -> None:
    """One track per string, so the fingering is stored in the file.

    If ``source_midi_path`` is given, that file is loaded and its instruments
    are replaced with our string tracks, preserving the original tempo map,
    key signature, and time signature.  Note times are converted from ticks
    to seconds using ``tempo_changes`` (or a constant ``bpm`` if not given).
    """
    if source_midi_path is not None:
        pm = pretty_midi.PrettyMIDI(str(source_midi_path))
        pm.instruments = []  # drop original instruments, keep tempo map etc.
    else:
        pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    tracks = {}
    for s in [0, *range(1, 7)]:
        name = "pitch only" if s == 0 else f"string {s}"
        inst = pretty_midi.Instrument(program=24, name=name)  # GM nylon/classical
        pm.instruments.append(inst)
        tracks[s] = inst
    for n in notes:
        s = int(n["s"])
        if s not in tracks:
            s = 0  # input MIDI has no string information
        start_sec = ticks_to_seconds(int(n["t"]), tempo_changes, ppq)
        end_sec = ticks_to_seconds(int(n["t"]) + max(1, int(n["dur"])), tempo_changes, ppq)
        tracks[s].notes.append(
            pretty_midi.Note(
                velocity=90,
                pitch=int(n["pitch"]),
                start=start_sec,
                end=end_sec,
            )
        )
    # A MIDI reader pairs note-offs with the *latest* open note-on of that
    # pitch.  When a string repeats a pitch and the first note still rings a
    # few ticks past the next onset (a 20-tick overlap is enough), the first
    # note-off ends the *second* note: it came out 15 ms long.  End each note
    # at the next same-pitch onset so every note-on has its own note-off.
    for inst in pm.instruments:
        by_pitch: dict[int, list] = defaultdict(list)
        for note in inst.notes:
            by_pitch[note.pitch].append(note)
        drop: set[int] = set()
        for same in by_pitch.values():
            same.sort(key=lambda n: (n.start, n.end))
            for prev, nxt in zip(same, same[1:]):
                if nxt.start - prev.start < 0.002:
                    drop.add(id(prev))  # same onset twice: keep the later one
                elif prev.end > nxt.start - 0.0005:
                    prev.end = max(prev.start + 0.001, nxt.start - 0.0005)
        if drop:
            inst.notes = [n for n in inst.notes if id(n) not in drop]
    pm.write(str(path))


def is_cuda_oom(exc: BaseException) -> bool:
    """True for a CUDA out-of-memory failure (including cuBLAS/cuDNN allocs)."""
    if isinstance(exc, getattr(torch.cuda, "OutOfMemoryError", ())):
        return True
    text = str(exc).lower()
    return isinstance(exc, RuntimeError) and any(
        marker in text
        for marker in (
            "out of memory",
            "cublas_status_alloc_failed",
            "cudnn_status_alloc_failed",
            "cuda error: out of memory",
        )
    )


def to_cpu(model, reason: str):
    """Move ``model`` to float32 on the CPU and release GPU memory."""
    print(f"[midi2tab] {reason}; falling back to the CPU", file=sys.stderr, flush=True)
    model = model.float().to("cpu").eval()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return "cpu", model


def feasible_capos(choice: str, min_pitch: int, max_capo: int) -> list[int]:
    """A capo above ``min_pitch - 40`` would need downtuning."""
    highest = max(0, min(6, max_capo, min_pitch - STANDARD[0]))
    if choice == "auto":
        return list(range(highest + 1))
    fixed = 0 if choice == "off" else int(choice)
    if not 0 <= fixed <= highest:
        raise SystemExit(f"capo {fixed} is not possible; the highest is {highest}")
    return [fixed]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="input MIDI file")
    ap.add_argument("--checkpoint", default="runs/finetune_t5_guitarset/best")
    ap.add_argument("--vocab", default="vocab/canonical.json")
    ap.add_argument("--out-dir", default="out/midi2tab")
    ap.add_argument("--capo", default="auto", help="auto, off, or 0-6")
    ap.add_argument("--max-capo", type=int, default=6)
    ap.add_argument("--width", type=int, default=120, help="max chars per tab line")
    ap.add_argument("--progress-file", default=None, help="live preview JSON")
    args = ap.parse_args()

    notes = quantise_notes(parse_midi(args.input).notes)
    notes.sort(key=lambda n: (n.t, n.pitch))
    if not notes:
        raise SystemExit("no notes in input")

    source = pretty_midi.PrettyMIDI(str(args.input))
    times, bpms = source.get_tempo_changes()
    tempo_changes = list(zip(times.tolist(), bpms.tolist())) if bpms.size else None

    def seconds(tick: int) -> float:
        return ticks_to_seconds(tick, tempo_changes, 960)

    capos = feasible_capos(args.capo, min(n.pitch for n in notes), args.max_capo)
    capo = choose_capo(notes, capos, seconds)
    # With a capo the model sees the song transposed down, so its frets are
    # relative to the capo like the solver's.
    heard = [Note(n.t, n.dur, n.pitch - capo, 0, 0) for n in notes]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    vocab = Vocab.load(args.vocab)
    model = T5ForConditionalGeneration.from_pretrained(args.checkpoint).eval()
    if device == "cuda":
        try:
            model.to(device).to(torch.bfloat16)
        except Exception as exc:  # noqa: BLE001 - only CUDA OOM is recoverable
            if not is_cuda_oom(exc):
                raise
            device, model = to_cpu(model, "the GPU is full while loading the model")

    def write_progress(payload: dict) -> None:
        if args.progress_file is None:
            return
        path = Path(args.progress_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_text(json.dumps(payload) + "\n", encoding="utf-8")
        tmp.replace(path)

    def preview(done: int, total: int, chosen: list) -> None:
        nodes = [Note(n.t, n.dur, n.pitch, *sf) for n, sf in zip(notes, chosen) if sf]
        busy = device == "cpu" and torch.cuda.is_available()
        write_progress({
            "stage": "tab", "final": False, "notes": done, "capo": capo,
            "auto_capo": args.capo == "auto", "device": device,
            "message": f"Fingered {done}/{total} notes…"
            + (" (on the CPU: the GPU is busy)" if busy else ""),
            "tab": render_tab(nodes, width=args.width, capo=capo),
        })

    try:
        prefs = score_positions(model, vocab, heard, preview)
    except Exception as exc:  # noqa: BLE001 - only CUDA OOM is recoverable
        if device != "cuda" or not is_cuda_oom(exc):
            raise
        device, model = to_cpu(model, "the GPU ran out of memory while decoding")
        prefs = score_positions(model, vocab, heard, preview)

    final, dropped, _ = solve(notes, capo, prefs, seconds)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_tab_midi(out / "final.mid", final, source_midi_path=args.input,
                   tempo_changes=tempo_changes)
    tab_text = render_tab([Note(n["t"], n["dur"], n["pitch"], n["s"], n["f"]) for n in final],
                          width=args.width, capo=capo)
    (out / "final_tab.txt").write_text(tab_text + "\n", encoding="utf-8")
    (out / "final.json").write_text(json.dumps(final, indent=1) + "\n", encoding="utf-8")
    report = {
        "input": str(args.input),
        "checkpoint": str(args.checkpoint),
        "capo": capo,
        "capo_feasible_max": max(capos),
        "input_notes": len(notes),
        "final_notes": len(final),
        "harmonics": sum(bool(n.get("harmonic")) for n in final),
        "dropped_chord_tones": dropped,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_progress({"stage": "tab", "final": True, "notes": len(final), "capo": capo,
                    "auto_capo": args.capo == "auto", "message": "Finalising the tab…",
                    "tab": tab_text})
    print(f"{len(final)} notes, {len(dropped)} dropped, "
          f"{report['harmonics']} harmonics, capo {capo} -> {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
