"""Ask the T5 how it would finger each note.

The input notes are ground truth, so the decoder's timeline is fixed and only
the ``TAB`` slots are open.  At each one the model's distribution is read over
the positions that sound the right pitch, and its favourite is fed back as
context.  Windows are as long as the training ones (512 tokens) and overlap, so
the model sees many notes on both sides of a choice.
"""

from __future__ import annotations

import math
from typing import Callable

import torch

from core.fretboard import STANDARD, positions
from core.quantise import encode_shifts
from tablature.tokenizer import (
    EOS_TOKEN,
    Vocab,
    _event_stream,
    notes_to_events,
    tab_token,
)

MAX_TOKENS = 500
CONTEXT = 32  # already-fingered notes repeated at the start of a window


def _window_end(notes, start: int, vocab: Vocab) -> int:
    """Last note (exclusive) whose encoder stream still fits."""
    end = min(len(notes), start + 170)
    while end > start + 1 and len(
        notes_to_events(notes[start:end], base_t=notes[start].t)
    ) > MAX_TOKENS:
        end -= 8
    return max(end, start + 1)


@torch.no_grad()
def score_positions(
    model,
    vocab: Vocab,
    notes,
    on_progress: Callable[[int, int, list], None] | None = None,
) -> list[dict[tuple[int, int], float]]:
    """``result[i][(s, f)]`` = negative log probability for ``notes[i]``.

    ``notes`` must be sorted by (t, pitch).
    """
    device = next(model.parameters()).device
    prefs: list[dict] = [{} for _ in notes]
    chosen: list[tuple[int, int] | None] = [None] * len(notes)
    done = 0
    while done < len(notes):
        start = max(0, done - CONTEXT)
        end = _window_end(notes, start, vocab)
        if end <= done:  # a dense context filled the window
            start = done
            end = _window_end(notes, start, vocab)
        window = notes[start:end]
        base = window[0].t
        enc = torch.tensor(
            [vocab.encode(notes_to_events(window, base_t=base))], device=device
        )
        encoded = model.get_encoder()(input_ids=enc)
        past = None
        pending = [vocab[EOS_TOKEN]]
        last_t = base
        index = {id(note): start + k for k, note in enumerate(window)}
        for time, is_on, note in _event_stream(window):
            if time > last_t:
                pending += vocab.encode(encode_shifts([time - last_t]))
                last_t = time
            if not is_on:
                continue
            i = index[id(note)]
            valid = [
                (s, f)
                for s, f in positions(note.pitch, STANDARD, 24)
                if tab_token(s, f) in vocab.token_to_id
            ]
            if not valid:
                continue
            if i >= done:
                out = model(
                    encoder_outputs=encoded,
                    decoder_input_ids=torch.tensor([pending], device=device),
                    past_key_values=past,
                    use_cache=True,
                )
                past, pending = out.past_key_values, []
                ids = [vocab[tab_token(s, f)] for s, f in valid]
                logp = torch.log_softmax(out.logits[0, -1, ids].float(), dim=0)
                prefs[i] = {p: -v for p, v in zip(valid, logp.tolist())}
                chosen[i] = min(prefs[i], key=prefs[i].get)
            if chosen[i] is not None:
                pending.append(vocab[tab_token(*chosen[i])])
        done = end
        if on_progress:
            on_progress(done, len(notes), chosen[:done])
    assert all(math.isfinite(v) for p in prefs for v in p.values())
    return prefs
