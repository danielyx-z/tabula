"""A full GPU must not fail a take: both GPU stages fall back to the CPU."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_midi2tab():
    spec = importlib.util.spec_from_file_location("m2t", ROOT / "scripts" / "midi2tab.py")
    module = importlib.util.module_from_spec(spec)
    old = sys.argv
    sys.argv = ["midi2tab"]
    try:
        sys.path.insert(0, str(ROOT))
        spec.loader.exec_module(module)
    finally:
        sys.argv = old
    return module


def test_cuda_oom_is_recognised() -> None:
    m2t = _load_midi2tab()
    assert m2t.is_cuda_oom(RuntimeError("CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling"))
    assert m2t.is_cuda_oom(RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB"))
    assert not m2t.is_cuda_oom(RuntimeError("shape mismatch"))
    assert not m2t.is_cuda_oom(ValueError("out of memory"))  # only RuntimeErrors count


def test_to_cpu_moves_the_model_to_float32_cpu() -> None:
    import torch

    m2t = _load_midi2tab()
    model = torch.nn.Linear(2, 2).to(torch.bfloat16)
    device, moved = m2t.to_cpu(model, "test")
    assert device == "cpu"
    assert next(moved.parameters()).dtype == torch.float32


def test_muscriptor_retries_on_the_cpu_when_the_gpu_is_full(tmp_path, monkeypatch) -> None:
    from transcribe import muscriptor

    audio = tmp_path / "a.wav"
    audio.write_bytes(b"RIFF")
    out = tmp_path / "out.mid"
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        if "--device" not in cmd:
            return subprocess.CompletedProcess(
                cmd, 1, stdout="", stderr="RuntimeError: CUDA error: CUBLAS_STATUS_ALLOC_FAILED"
            )
        out.write_bytes(b"MThd")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(muscriptor, "find_muscriptor", lambda: ["muscriptor"])
    monkeypatch.setattr(muscriptor.subprocess, "run", fake_run)
    monkeypatch.delenv("TABULA_MUSCRIPTOR_DEVICE", raising=False)
    info = muscriptor.transcribe_audio(audio, out)
    assert len(calls) == 2
    assert calls[1][-2:] == ["--device", "cpu"]
    assert info["command"][-2:] == ["--device", "cpu"]


def test_muscriptor_does_not_retry_other_failures(tmp_path, monkeypatch) -> None:
    from transcribe import muscriptor

    audio = tmp_path / "a.wav"
    audio.write_bytes(b"RIFF")
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="bad audio file")

    monkeypatch.setattr(muscriptor, "find_muscriptor", lambda: ["muscriptor"])
    monkeypatch.setattr(muscriptor.subprocess, "run", fake_run)
    monkeypatch.delenv("TABULA_MUSCRIPTOR_DEVICE", raising=False)
    with pytest.raises(RuntimeError, match="bad audio file"):
        muscriptor.transcribe_audio(audio, tmp_path / "o.mid")
    assert len(calls) == 1
