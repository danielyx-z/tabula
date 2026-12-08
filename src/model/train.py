"""Training and evaluation for the Fretting-Transformer T5.

Paper choices: the reduced T5 of :mod:`model.model`, Adafactor with its
self-adaptive learning rate (``--lr`` switches to a fixed-rate cosine
schedule), plain cross-entropy and 512-token training chunks.  Evaluation uses
the same scoring and solver as the app (``model.score``, ``tablature.fingering``).
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass, fields
from functools import partial
from itertools import count
from pathlib import Path

import numpy as np
import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader, Dataset
from transformers import T5ForConditionalGeneration, get_cosine_schedule_with_warmup
from transformers.optimization import Adafactor

from corpus.chunk_store import ChunkStore, get_chunk_store
from corpus.dataset import iter_tracks, records_to_notes
from model.chunk import MAX_TOKENS
from model.model import count_parameters, make_model
from model.score import score_positions
from tablature.fingering import solve
from tablature.tokenizer import DEFAULT_VOCAB, EOS_TOKEN, PAD_TOKEN, Vocab


@dataclass
class TrainConfig:
    """Every field is also a command line flag (``--grad-accum`` and so on)."""

    data_dir: str = "data/processed_guitarset"
    vocab_path: str = "vocab/guitarset.json"
    output_dir: str = "runs/pretrain_t5_guitarset"
    init_from: str = ""          # weights only, fresh optimizer (fine-tuning)
    resume_from: str = ""        # weights, optimizer, schedule and counters
    lr: float = 0.0              # 0 = Adafactor self-adaptive
    weight_decay: float = 0.0
    warmup_ratio: float = 0.02
    grad_accum: int = 8
    batch_size: int = 8
    max_grad_norm: float = 1.0
    bf16: bool = True
    grad_checkpointing: bool = False
    dropout: float = 0.1
    patience: int = 10           # validations without improvement before stopping
    min_delta: float = 1e-4
    max_steps: int = 30000       # optimizer steps, as are the cadences below
    log_every: int = 100
    eval_every: int = 500        # validation loss
    eval_loss_batches: int = 0   # 0 = all validation chunks
    metrics_every: int = 2500    # whole-track tab accuracy; 0 disables
    eval_batches: int = 10       # tracks used for it
    save_every: int = 2500
    max_len: int = MAX_TOKENS
    max_tracks: int = 0          # 0 = all
    seed: int = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ChunkDataset(Dataset):
    """Map-style view over a pre-tokenised :class:`ChunkStore`."""

    def __init__(self, store: ChunkStore):
        self.store = store

    def __len__(self) -> int:
        return len(self.store)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        s = self.store
        parts = {"input_ids": (s.enc, s.enc_off), "decoder_input_ids": (s.dec, s.dec_off),
                 "labels": (s.lab, s.lab_off)}
        return {name: torch.from_numpy(data[off[i]:off[i + 1]].astype(np.int64))
                for name, (data, off) in parts.items()}


def collate_fn(batch, pad_id: int = 0, max_len: int = MAX_TOKENS) -> dict[str, torch.Tensor]:
    """Pad encoder/decoder sequences and build T5 attention masks."""

    def pad(name: str, value: int, width: int) -> torch.Tensor:
        out = torch.full((len(batch), width), value, dtype=torch.long)
        for row, item in zip(out, batch):
            row[: min(len(item[name]), width)] = item[name][:width]
        return out

    enc_width = min(max_len, max(len(x["input_ids"]) for x in batch))
    dec_width = min(max_len, max(len(x["decoder_input_ids"]) for x in batch))
    enc = pad("input_ids", pad_id, enc_width)
    dec = pad("decoder_input_ids", pad_id, dec_width)
    return {
        "input_ids": enc,
        "attention_mask": (enc != pad_id).long(),
        "decoder_input_ids": dec,
        "decoder_attention_mask": (dec != pad_id).long(),
        "labels": pad("labels", -100, dec_width),
    }


def _loader(store: ChunkStore, batch_size: int, pad_id: int, max_len: int, seed: int) -> DataLoader:
    return DataLoader(
        ChunkDataset(store), batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        collate_fn=partial(collate_fn, pad_id=pad_id, max_len=max_len),
    )


def _forever(store, batch_size, pad_id, max_len, seed):
    """Batches without end, reshuffled each pass."""
    for epoch in count():
        yield from _loader(store, batch_size, pad_id, max_len, seed + epoch)


@torch.no_grad()
def evaluate_loss(model, store, pad_id, accelerator, cfg: TrainConfig) -> float:
    """Teacher-forced validation loss; used for early stopping."""
    model.eval()
    total, tokens = 0.0, 0
    # A fixed seed keeps successive validations comparable.
    for i, batch in enumerate(_loader(store, cfg.batch_size, pad_id, cfg.max_len, 0)):
        if cfg.eval_loss_batches and i >= cfg.eval_loss_batches:
            break
        batch = {k: v.to(accelerator.device) for k, v in batch.items()}
        with accelerator.autocast():
            loss = model(**batch).loss
        n = int((batch["labels"] != -100).sum())
        total, tokens = total + float(loss) * n, tokens + n
    model.train()
    return total / tokens if tokens else float("inf")


@torch.no_grad()
def evaluate(model, data_dir: str, split: str, vocab: Vocab, tracks: int = 10, seed: int = 0) -> dict:
    """Tab accuracy on whole tracks, as the app would finger them.

    ``model_*`` is the T5's own favourite position per note, ``app_*`` the
    playable path the solver picks with its help, and ``app_kept`` the share of
    notes that path keeps.
    """
    was_training = model.training
    model.eval()
    total = model_string = app_string = kept = 0
    for index, (_, records) in enumerate(iter_tracks(data_dir, split=split, shuffle=True, seed=seed)):
        if index >= tracks:
            break
        notes = sorted(records_to_notes(records), key=lambda n: (n.t, n.pitch))
        prefs = score_positions(model, vocab, notes)
        total += len(notes)
        model_string += sum(bool(p) and min(p, key=p.get)[0] == n.s for n, p in zip(notes, prefs))
        # A pitch alone does not identify a note, so compare per (tick, pitch).
        truth = {(n.t, n.pitch): n.s for n in notes}
        final = solve(notes, 0, prefs)[0]
        kept += len(final)
        app_string += sum(truth[(n["t"], n["pitch"])] == n["s"] for n in final)
    model.train(was_training)
    total = max(total, 1)
    return {"notes": total, "model_tab_accuracy": model_string / total,
            "app_tab_accuracy": app_string / total, "app_kept": kept / total}


def format_metrics(metrics: dict) -> str:
    return " | ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in metrics.items())


def _load_model(cfg: TrainConfig, vocab: Vocab):
    """A fresh T5, or the checkpoint's weights (and its vocabulary if different)."""
    checkpoint = cfg.resume_from or cfg.init_from
    if not checkpoint:
        return make_model(vocab.size, vocab[PAD_TOKEN], vocab[EOS_TOKEN], dropout_rate=cfg.dropout), vocab
    model = T5ForConditionalGeneration.from_pretrained(checkpoint)
    if model.config.vocab_size != vocab.size:
        saved = Path(checkpoint) / "vocab.json"
        if not saved.exists():
            raise ValueError(f"checkpoint vocab ({model.config.vocab_size}) != vocab file ({vocab.size})")
        vocab = Vocab.load(saved)
    return model, vocab


def train(cfg: TrainConfig) -> None:
    if min(cfg.batch_size, cfg.grad_accum, cfg.max_steps, cfg.log_every, cfg.eval_every, cfg.save_every) <= 0:
        raise ValueError("batch size, accumulation, max steps and cadences must be positive")
    if cfg.resume_from and cfg.init_from:
        raise ValueError("--resume-from and --init-from are mutually exclusive")

    use_bf16 = cfg.bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    accelerator = Accelerator(mixed_precision="bf16" if use_bf16 else "no",
                              gradient_accumulation_steps=cfg.grad_accum)
    say = accelerator.print
    set_seed(cfg.seed)

    vocab = Vocab.load(cfg.vocab_path) if Path(cfg.vocab_path).exists() else DEFAULT_VOCAB
    model, vocab = _load_model(cfg, vocab)
    pad_id = vocab[PAD_TOKEN]
    if cfg.max_len > model.config.max_position_embeddings:
        raise ValueError(f"--max-len exceeds {model.config.max_position_embeddings}")
    if cfg.grad_checkpointing:
        model.gradient_checkpointing_enable()
    model.config.use_cache = False
    say(f"T5 {count_parameters(model)[0] / 1e6:.2f}M params | vocab {vocab.size} | "
        f"{accelerator.device} | bf16 {use_bf16}")

    if cfg.lr:
        optimizer = Adafactor(model.parameters(), lr=cfg.lr, scale_parameter=False, relative_step=False,
                              warmup_init=False, weight_decay=cfg.weight_decay)
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, max(1, int(cfg.max_steps * cfg.warmup_ratio)), cfg.max_steps)
        model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)
    else:
        optimizer = Adafactor(model.parameters(), lr=None, scale_parameter=True, relative_step=True,
                              warmup_init=True, weight_decay=cfg.weight_decay)
        scheduler = None
        model, optimizer = accelerator.prepare(model, optimizer)

    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "train_config.json").write_text(json.dumps(asdict(cfg), indent=2))

    state = {"update_step": 0, "best_val_loss": float("inf"), "patience_counter": 0}
    if cfg.resume_from:
        saved = Path(cfg.resume_from) / "trainer_state.pt"
        if saved.exists():
            payload = torch.load(saved, map_location="cpu", weights_only=False)
            optimizer.load_state_dict(payload["optimizer"])
            if scheduler is not None and payload.get("scheduler") is not None:
                scheduler.load_state_dict(payload["scheduler"])
            state.update({k: payload[k] for k in state if k in payload})
            say(f"resumed at step {state['update_step']}")
        else:
            say(f"no trainer_state.pt in {cfg.resume_from}; weights and vocabulary only")

    def save(name: str) -> None:
        directory = output / name
        accelerator.unwrap_model(model).save_pretrained(directory)
        vocab.save(directory / "vocab.json")
        payload = {"optimizer": optimizer.state_dict(), **state}
        if scheduler is not None:
            payload["scheduler"] = scheduler.state_dict()
        torch.save(payload, directory / "trainer_state.pt")

    train_store = get_chunk_store(cfg.data_dir, "train", vocab, cfg.max_len, max_tracks=cfg.max_tracks)
    if not len(train_store):
        raise RuntimeError(f"no training chunks in {cfg.data_dir}")
    valid_store = get_chunk_store(cfg.data_dir, "valid", vocab, cfg.max_len)
    say(f"{len(train_store)} training chunks")
    batches = _forever(train_store, cfg.batch_size, pad_id, cfg.max_len, cfg.seed + state["update_step"])

    model.train()
    last_metrics = state["update_step"]
    while state["update_step"] < cfg.max_steps:
        batch = {k: v.to(accelerator.device) for k, v in next(batches).items()}
        with accelerator.accumulate(model):
            loss = model(**batch).loss
            accelerator.backward(loss)
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            optimizer.zero_grad()
        if not accelerator.sync_gradients:
            continue

        state["update_step"] += 1
        step = state["update_step"]
        if step % cfg.log_every == 0:
            say(f"step {step} | loss {loss.item():.4f}")
        if step % cfg.eval_every == 0:
            val_loss = evaluate_loss(model, valid_store, pad_id, accelerator, cfg)
            say(f"validation loss @ step {step}: {val_loss:.4f}")
            if val_loss < state["best_val_loss"] - cfg.min_delta:
                state.update(best_val_loss=val_loss, patience_counter=0)
                save("best")
            else:
                state["patience_counter"] += 1
                if state["patience_counter"] >= cfg.patience:
                    say(f"early stopping at step {step}")
                    break
            if cfg.metrics_every and step - last_metrics >= cfg.metrics_every:
                last_metrics = step
                metrics = evaluate(accelerator.unwrap_model(model), cfg.data_dir, "valid", vocab,
                                   cfg.eval_batches, cfg.seed + 1)
                say(format_metrics(metrics))
        if step % cfg.save_every == 0:
            save(f"checkpoint-{step}")
    save("final")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for field in fields(TrainConfig):
        flag = "--" + field.name.replace("_", "-")
        if isinstance(field.default, bool):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=field.default)
        else:
            parser.add_argument(flag, type=type(field.default), default=field.default)
    train(TrainConfig(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
