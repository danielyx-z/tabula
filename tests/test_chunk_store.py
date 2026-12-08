"""The pre-tokenised chunk store, on a tiny synthetic corpus."""

import os
from pathlib import Path

import numpy as np
import pytest

from core.fretboard import STANDARD
from core.schema import Note
from corpus.chunk_store import ChunkStore, build_chunk_store, get_chunk_store
from corpus.dataset import ShardWriter, iter_tracks, notes_to_array, records_to_notes
from model.chunk import ChunkConfig, make_training_chunks
from tablature.tokenizer import DEFAULT_VOCAB


def make_track(n: int, start: int, seed: int) -> list[Note]:
    rng = np.random.default_rng(seed)
    notes = []
    t = start
    for _ in range(n):
        s = int(rng.integers(1, 7))
        f = int(rng.integers(0, 12))
        notes.append(Note(t=t, dur=240, pitch=STANDARD[s - 1] + f, s=s, f=f))
        t += 240 if rng.random() < 0.6 else 480
    return notes


def write_corpus(root: Path) -> None:
    writer = ShardWriter(root)
    for i in range(6):
        split = "train" if i < 4 else "valid"
        notes = make_track(40 + 5 * i, start=20, seed=i)
        writer.add(
            {"id": i, "split": split, "source": f"t{i}.mid", "song": f"s{i}"},
            notes_to_array(notes),
        )
    writer.close()


@pytest.fixture
def root(tmp_path: Path) -> Path:
    write_corpus(tmp_path)
    return tmp_path


def reference_chunks(root: Path, split: str) -> list:
    out = []
    for meta, arr in iter_tracks(root, split=split):
        for chunk in make_training_chunks(
            records_to_notes(arr), DEFAULT_VOCAB, meta["id"], ChunkConfig(max_tokens=512)
        ):
            if chunk.enc_tokens and chunk.labels:
                out.append(chunk)
    return out


def test_matches_direct_chunking(root: Path) -> None:
    store = build_chunk_store(root, "train", DEFAULT_VOCAB, 512)
    chunks = [
        c for meta, arr in iter_tracks(root, split="train")
        for c in make_training_chunks(records_to_notes(arr), DEFAULT_VOCAB, meta["id"], ChunkConfig())
    ]
    assert len(store) == len(chunks) == len(store.track_ids)
    for i, chunk in enumerate(chunks):
        assert store.enc[store.enc_off[i]:store.enc_off[i + 1]].tolist() == chunk.enc_tokens
        assert store.dec[store.dec_off[i]:store.dec_off[i + 1]].tolist() == chunk.dec_tokens
        assert store.lab[store.lab_off[i]:store.lab_off[i + 1]].tolist() == chunk.labels
    assert len(build_chunk_store(root, "valid", DEFAULT_VOCAB, 512))

    store.save(root / "store.npz")
    back = ChunkStore.load(root / "store.npz")
    for name in ("enc", "dec", "lab", "lab_off", "track_ids"):
        assert np.array_equal(getattr(back, name), getattr(store, name))


def test_cache(root: Path) -> None:
    cached = lambda: len(list((root / ".chunk_cache").glob("*.npz")))
    first = get_chunk_store(root, "train", DEFAULT_VOCAB, 512)
    assert np.array_equal(first.enc, get_chunk_store(root, "train", DEFAULT_VOCAB, 512).enc)
    assert cached() == 1
    get_chunk_store(root, "train", DEFAULT_VOCAB, 256)
    assert cached() == 2  # the token cap is part of the key
    target = sorted(p for p in root.glob("shard-*") if p.is_dir())[0] / "tracks.jsonl"
    os.utime(target, ns=(target.stat().st_atime_ns, target.stat().st_mtime_ns + 1))
    get_chunk_store(root, "train", DEFAULT_VOCAB, 512)
    assert cached() == 3  # so is the shard content

    blocked = root / "readonly"
    blocked.mkdir(mode=0o500)
    try:
        assert len(get_chunk_store(root, "train", DEFAULT_VOCAB, 512, cache_dir=blocked))
    finally:
        blocked.chmod(0o700)
