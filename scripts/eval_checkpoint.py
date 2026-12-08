#!/usr/bin/env python3
"""Tab accuracy of a checkpoint on whole tracks.

    PYTHONPATH=src .venv/bin/python3 scripts/eval_checkpoint.py \\
        --checkpoint runs/finetune_t5_guitarset/best --tracks 10
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from transformers import T5ForConditionalGeneration

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from model.train import evaluate, format_metrics  # noqa: E402
from tablature.tokenizer import Vocab  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-dir", default=str(ROOT / "data/processed_guitarset"))
    ap.add_argument("--vocab", default=str(ROOT / "vocab/canonical.json"))
    ap.add_argument("--split", default="valid")
    ap.add_argument("--tracks", type=int, default=10)
    args = ap.parse_args()

    vocab = Vocab.load(args.vocab)
    model = T5ForConditionalGeneration.from_pretrained(args.checkpoint)
    if model.config.vocab_size != vocab.size:
        raise SystemExit(f"checkpoint vocab {model.config.vocab_size} != vocab {vocab.size}")
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    print(format_metrics(evaluate(model, args.data_dir, args.split, vocab, args.tracks)))


if __name__ == "__main__":
    main()
