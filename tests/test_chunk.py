"""Training chunks never split a chord and emit its strings low to high."""

from core.fretboard import STANDARD
from core.schema import Note
from model.chunk import ChunkConfig, _avoid_chord_split, make_training_chunks
from tablature.tokenizer import DEFAULT_VOCAB


def note(t, s):
    return Note(t=t, dur=240, pitch=STANDARD[s - 1], s=s, f=0)


NOTES = [note(0, 1), note(240, 2), note(480, 1), note(480, 2), note(480, 3), note(720, 4)]


def test_boundary_moves_off_a_chord() -> None:
    assert _avoid_chord_split(NOTES, 0, 4, 6) == 2
    assert _avoid_chord_split(NOTES, 2, 4, 6) == 5
    assert _avoid_chord_split(NOTES, 0, 2, 6) == 2


def test_chunks_cover_all_notes_without_splitting_chords() -> None:
    for config in (ChunkConfig(training_chunk_notes=2), ChunkConfig(max_tokens=40)):
        chunks = make_training_chunks(NOTES, DEFAULT_VOCAB, "x", config)
        assert sum(c.meta["num_notes"] for c in chunks) == len(NOTES)
        for chunk in chunks:
            start, end = chunk.meta["note_start"], chunk.meta["note_end"]
            assert not start or NOTES[start - 1].t != NOTES[start].t
            assert end == len(NOTES) or NOTES[end - 1].t != NOTES[end].t


def test_chord_strings_are_ascending() -> None:
    notes = [note(960, s) for s in (6, 3, 1, 4)] + [note(1200, 2)]
    (chunk,) = make_training_chunks(notes, DEFAULT_VOCAB, "x", ChunkConfig(max_tokens=256))
    tokens = DEFAULT_VOCAB.decode(chunk.dec_tokens)
    assert [t for t in tokens if t.startswith("TAB<")] == [f"TAB<{s},0>" for s in (1, 3, 4, 6, 2)]
