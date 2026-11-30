"""Web app: source audio + MIDI transcription -> Guitar Pro tab.

FastAPI serves the workbench and labeller, and the pipeline runs in
subprocesses. ``main()`` binds to the Tailscale address by default so other
tailnet machines can reach it.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import ipaddress
import json
import mimetypes
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

import guitarpro
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    PlainTextResponse,
    Response,
)
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.exceptions import HTTPException as StarletteHTTPException

_EARLY_REPO = Path(__file__).resolve().parents[1]
if str(_EARLY_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_EARLY_REPO / "src"))

try:
    from webapp.gp5 import build_gp5 as build_legacy_gp5
    from webapp import job_queue
except ImportError:  # Allow ``python webapp/server.py`` as well as ``-m webapp.server``.
    from gp5 import build_gp5 as build_legacy_gp5
    import job_queue

from transcribe import MuscriptorUnavailable, default_model, transcribe_audio
from tabfeatures.labeling.store import (
    LABEL_ROOT,
    append_labels,
    create_session,
    export_labels,
    label_state,
    list_sessions,
    mark_reviewed,
    remove_session,
    write_candidates,
    write_meta,
)
from tabfeatures.midi_groups import load_note_groups, normalise_bar_offset
from audio.synth import DEFAULT_SF2, render_midi_file_to_wav, render_note_sample

REPO = Path(__file__).resolve().parents[1]
WEB = Path(__file__).resolve().parent


def _project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (REPO / path)


JOBS = _project_path(os.environ.get("TABULA_JOBS_DIR") or WEB / "jobs")


CHECKPOINT = _project_path(os.environ.get(
    "TABULA_CHECKPOINT", "runs/finetune_t5_guitarset/best"
))
VOCAB = _project_path(os.environ.get("TABULA_VOCAB", "vocab/canonical.json"))
PYTHON = os.environ.get("TABULA_PYTHON", sys.executable)
MAX_AUDIO_MB = int(os.environ.get("TABULA_MAX_AUDIO_MB", "20"))
MAX_MIDI_MB = int(os.environ.get("TABULA_MAX_MIDI_MB", "8"))
MAX_UPLOAD_MB = int(
    os.environ.get("TABULA_MAX_UPLOAD_MB", str(MAX_AUDIO_MB + MAX_MIDI_MB + 16))
)
CONVERT_TIMEOUT = int(os.environ.get("TABULA_CONVERT_TIMEOUT", "900"))
AUDIO_TIMEOUT = int(os.environ.get("TABULA_AUDIO_TIMEOUT", "180"))
DOWNLOAD_TIMEOUT = int(os.environ.get("TABULA_DOWNLOAD_TIMEOUT", "300"))
ALLOW_URLS = os.environ.get("TABULA_ALLOW_URLS", "1") != "0"
# Remove notes the dead-note classifier calls noise (hallucinated tails, taps).
# On by default; the model was retrained with the Valentine labels.  Set
# TABULA_DROP_NOISE=0 to keep every note MuScriptor heard.
DROP_NOISE = os.environ.get("TABULA_DROP_NOISE", "1") != "0"
# Optional comma-separated host allowlist for link downloads.  A public
# deployment sets it to the media sites it wants to proxy so the server cannot
# be used as a general-purpose fetcher (and so a public hostname cannot hide an
# internal address).  Empty means any public http(s) host.
ALLOWED_URL_HOSTS = tuple(
    host.strip().lower().rstrip(".")
    for host in os.environ.get("TABULA_URL_HOSTS", "").split(",")
    if host.strip()
)
MUSCRIPTOR_MODEL = os.environ.get("TABULA_MUSCRIPTOR_MODEL") or default_model()
MUSCRIPTOR_INSTRUMENTS = os.environ.get("TABULA_MUSCRIPTOR_INSTRUMENTS", "").strip()
GUITAR_INSTRUMENTS = {
    "acoustic": "acoustic_guitar",
    "electric": "clean_electric_guitar",
}
DEFAULT_GUITAR = "acoustic"
MUSCRIPTOR_GRID = int(os.environ.get("TABULA_MUSCRIPTOR_GRID", "8"))
MUSCRIPTOR_QUANTIZE = os.environ.get("TABULA_MUSCRIPTOR_QUANTIZE", "0") != "0"
# Dead-note classifier cutoff.  The model file ships 0.9, which leaves
# confident-but-borderline muted plucks (0.6-0.9) sounding pitched; 0.65
# matches what the ear hears.  Set TABULA_DEAD_THRESHOLD to change it, or an
# empty string to fall back to the model's own threshold.
DEAD_THRESHOLD = os.environ.get("TABULA_DEAD_THRESHOLD", "0.65").strip()
MAX_CAPO = min(6, int(os.environ.get("TABULA_MAX_CAPO", "6")))
# Behind Cloudflare the interactive docs are dead weight (and advertise the
# API), so a public deployment can switch them off.
PUBLIC = os.environ.get("TABULA_PUBLIC", "0") != "0"

AUDIO_SUFFIXES = {
    ".wav", ".flac", ".ogg", ".oga", ".mp3", ".m4a", ".m4b", ".aac",
    ".aif", ".aiff", ".aifc", ".opus", ".wma",
    # Containers ffmpeg decodes (the video track is dropped): YouTube downloads
    # and phone recordings.  Keep in sync with AUDIO_NAME in app.js.
    ".webm", ".weba", ".mka", ".mp4", ".3gp", ".caf", ".ac3", ".wv",
}
MIDI_SUFFIXES = {".mid", ".midi"}

CONVERT_LOCK = threading.Lock()
JOBS.mkdir(parents=True, exist_ok=True)
# One conversion at a time keeps the GPU work serialised; two takes may wait.
QUEUE = job_queue.JobQueue(max_waiting=2)
BUDGET = job_queue.Budget(JOBS / ".budget.sqlite3")
MONITOR_SAMPLE_ROOT = _project_path(
    os.environ.get("TABULA_MONITOR_SAMPLES", "data/models/monitor_samples")
)
CACHE_ROOT = _project_path(os.environ.get("TABULA_CACHE", "data/cache"))
CACHE_VERSION = "v1"


def _startup_maintenance() -> None:
    """Clear interrupted takes and drop expired ones before serving."""
    recovered = job_queue.recover_jobs(JOBS)
    if recovered:
        print(f"Jobs: marked {recovered} interrupted take(s) as failed.", flush=True)
    job_queue.cleanup_jobs(JOBS, running=QUEUE.active())


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    _startup_maintenance()
    yield


app = FastAPI(
    title="Tabula",
    description="Audio + MIDI to Guitar Pro tablature.",
    docs_url=None if PUBLIC else "/api/docs",
    redoc_url=None,
    openapi_url=None if PUBLIC else "/api/openapi.json",
    lifespan=_lifespan,
)
templates = Jinja2Templates(directory=str(WEB / "templates"))

# Python's mimetypes table is missing a few types used by the vendored player.
for suffix, mime in (
    (".mjs", "text/javascript"),
    (".sf2", "audio/x-soundfont"),
    (".woff2", "font/woff2"),
    (".woff", "font/woff"),
    (".otf", "font/otf"),
    (".gp5", "application/x-guitar-pro"),
    (".mid", "audio/midi"),
    (".midi", "audio/midi"),
    (".wav", "audio/wav"),
):
    mimetypes.add_type(mime, suffix)


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _load_notes(path: Path) -> list[dict]:
    payload = _load_json(path)
    if isinstance(payload, dict):
        payload = payload.get("notes", [])
    if not isinstance(payload, list):
        raise ValueError(f"{path} does not contain a note list")
    return payload


def _summary(
    report: dict,
    records: list[dict],
    exported: dict,
    pipeline: dict | None = None,
) -> dict:
    capo = int(report.get("capo", 0))
    trials = report.get("capo_scores") or []
    selected = next((item for item in trials if item.get("capo") == capo), {})
    open_notes = selected.get("open_notes")
    if open_notes is None:
        open_notes = sum(1 for note in records if int(note.get("f", -1)) == 0)
    notes = int(report.get("final_notes") or len(records))
    pipeline = pipeline or {}
    alignment = pipeline.get("alignment") or {}
    dead_notes = pipeline.get("dead_notes", exported.get("dead_notes", 0))
    hp = pipeline.get("hp_applied", 0)
    non_note = (pipeline.get("non_note") or {}).get("converted", 0)
    return {
        "capo": capo,
        "feasible_max": report.get("capo_feasible_max"),
        "notes": notes,
        "open_notes": open_notes,
        "open_rate": selected.get("open_rate"),
        "high_notes": selected.get("high_notes"),
        "high_rate": selected.get("high_rate"),
        "max_fret": selected.get("max_fret"),
        "mean_fret": selected.get("mean_fret"),
        "dropped": len(report.get("dropped_chord_tones") or []),
        "postprocessing": report.get("postprocessing") or {},
        "raw_difficulty": report.get("raw_difficulty"),
        "dead_notes": int(dead_notes or 0),
        "non_note": int(non_note or 0),
        "hp": int(hp or 0),
        "match_rate": alignment.get("match_rate"),
        "offset_sec": alignment.get("applied_offset_sec"),
        "grid_ticks": pipeline.get("grid_ticks"),
        "exported": exported,
    }


def _size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


def _normalize_audio(source: Path, destination: Path) -> Path:
    """Decode any browser-friendly audio file to a small mono WAV."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        # librosa can read WAV/FLAC/OGG natively. If ffmpeg is missing, let the
        # pipeline try the original file rather than rejecting a valid take.
        if source.suffix.lower() in {".wav", ".flac", ".ogg", ".oga"}:
            return source
        raise RuntimeError("ffmpeg is required to decode this audio format.")

    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(source), "-vn", "-ac", "1", "-ar", "22050",
        "-c:a", "pcm_s16le", str(destination),
    ]
    try:
        result = subprocess.run(
            command,
            text=True,
            capture_output=True,
            timeout=AUDIO_TIMEOUT,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"Audio decoding took longer than {AUDIO_TIMEOUT} seconds."
        ) from exc
    except OSError as exc:
        raise RuntimeError(f"Could not start ffmpeg: {exc}") from exc
    if result.returncode != 0 or not destination.exists():
        log = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(log[-3000:] or "ffmpeg could not decode the recording.")
    return destination


def _parse_guitar(value: str) -> str:
    """Validate the workbench guitar choice and return its short key."""
    key = str(value or "").strip().lower() or DEFAULT_GUITAR
    if key not in GUITAR_INSTRUMENTS:
        raise ValueError("Choose the acoustic or electric guitar.")
    return key


def _guitar_instrument(guitar: str) -> str:
    """Map a guitar key to the MuScriptor instrument name."""
    if MUSCRIPTOR_INSTRUMENTS:
        return MUSCRIPTOR_INSTRUMENTS
    return GUITAR_INSTRUMENTS.get(guitar, GUITAR_INSTRUMENTS[DEFAULT_GUITAR])


def _parse_beam(value: str) -> int:
    """Validate the decoder beam size (1 = greedy)."""
    raw = str(value or "").strip()
    if not raw:
        return 1
    try:
        beam = int(raw)
    except ValueError as exc:
        raise ValueError("Choose a beam size between 1 and 8.") from exc
    if not 1 <= beam <= 8:
        raise ValueError("Choose a beam size between 1 and 8.")
    return beam


def _parse_quantize(value: str) -> tuple[bool, int]:
    """Validate MuScriptor's pre-quantization: off, 1/16, 1/32 or 1/64."""
    raw = str(value or "off").strip().lower()
    if raw in {"", "off", "0", "none", "no"}:
        return False, MUSCRIPTOR_GRID
    if raw not in {"4", "8", "16"}:
        raise ValueError("Choose a quantization grid of 1/16, 1/32 or 1/64.")
    return True, int(raw)


def _parse_dead_threshold(value: str) -> float | None:
    """Validate the optional dead-note threshold override."""
    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        threshold = float(raw)
    except ValueError as exc:
        raise ValueError(
            "The dead-note threshold must be a number from 0 to 1."
        ) from exc
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("The dead-note threshold must be a number from 0 to 1.")
    return threshold


STRUM_CHOICES = ("off", "low", "normal", "high")


def _parse_strum(value: str) -> str:
    """Downstroke detection sensitivity chosen in Advanced."""
    raw = str(value or "").strip().lower() or "normal"
    if raw not in STRUM_CHOICES:
        raise ValueError("Downstroke sensitivity must be Off, Low, Normal or High.")
    return raw


def _local_transcribe(
    audio_path: Path,
    out_path: Path,
    guitar: str = DEFAULT_GUITAR,
    *,
    quantize: bool = MUSCRIPTOR_QUANTIZE,
    grid: int = MUSCRIPTOR_GRID,
    on_fallback=None,
) -> None:
    """Run the local small MuScriptor model, preserving the tempo map."""
    transcribe_audio(
        audio_path,
        out_path,
        model=MUSCRIPTOR_MODEL,
        instrument=_guitar_instrument(guitar),
        quantize=quantize,
        grid=grid,
        timeout=CONVERT_TIMEOUT,
        on_fallback=on_fallback,
    )


def _run_conversion(command: list[str]) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    src = str(REPO / "src")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = src + (os.pathsep + existing if existing else "")
    env.setdefault("PYTHONUNBUFFERED", "1")
    with CONVERT_LOCK:
        return subprocess.run(
            command,
            cwd=str(REPO),
            env=env,
            text=True,
            capture_output=True,
            timeout=CONVERT_TIMEOUT,
        )


def _error(message: str, status: int = 400, detail: str | None = None):
    payload = {"error": message}
    if detail:
        payload["detail"] = detail
    return JSONResponse(payload, status_code=status)


def _rate_limited(message: str, retry_after: int = 60):
    return JSONResponse(
        {"error": message},
        status_code=429,
        headers={"Retry-After": str(retry_after)},
    )


def _client_ip(request: Request) -> str:
    """The caller's address, honouring the first hop Caddy/Cloudflare adds."""
    forwarded = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
    if forwarded:
        return forwarded
    return request.client.host if request.client else "unknown"


@app.get("/")
def index(request: Request):
    local = _is_private_client(_client_ip(request))
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "max_audio_mb": MAX_AUDIO_MB,
            "max_midi_mb": MAX_MIDI_MB,
            "max_upload_mb": MAX_UPLOAD_MB,
            "checkpoint_ready": CHECKPOINT.exists(),
            "vocab_ready": VOCAB.exists(),
            "url_downloads": ALLOW_URLS and _ytdlp_available(),
            "client_local": local,
            "labeller_local": local,
            "dead_threshold": DEAD_THRESHOLD or "0.65",
            "quantize_default": (
                str(MUSCRIPTOR_GRID) if MUSCRIPTOR_QUANTIZE else "off"
            ),
        },
    )


_GPU_CACHE: dict = {"at": 0.0, "value": None}
_GPU_LOCK = threading.Lock()


def _read_gpu() -> dict | None:
    """GPU utilisation from ``nvidia-smi`` (no Python dependency), cached 2 s."""
    with _GPU_LOCK:
        now = time.monotonic()
        if now - _GPU_CACHE["at"] < 2.0:
            return _GPU_CACHE["value"]
        value = None
        exe = shutil.which("nvidia-smi")
        if exe:
            try:
                out = subprocess.run(
                    [
                        exe,
                        "--query-gpu=utilization.gpu,memory.used,memory.total",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=3,
                ).stdout.splitlines()
                if out:
                    util, used, total = (float(x) for x in out[0].split(","))
                    value = {
                        "util": int(round(util)),
                        "mem_used_mb": int(used),
                        "mem_total_mb": int(total),
                    }
            except (OSError, ValueError, subprocess.SubprocessError):
                value = None
        _GPU_CACHE.update(at=now, value=value)
        return value


@app.get("/api/gpu")
def gpu_status():
    return {"gpu": _read_gpu()}


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "checkpoint": str(CHECKPOINT),
        "checkpoint_ready": CHECKPOINT.exists(),
        "vocab": str(VOCAB),
        "vocab_ready": VOCAB.exists(),
        "jobs": len([p for p in JOBS.iterdir() if p.is_dir()]),
        "max_audio_mb": MAX_AUDIO_MB,
        "max_midi_mb": MAX_MIDI_MB,
        "url_downloads": ALLOW_URLS and _ytdlp_available(),
    }


def _stop_process(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass


def _log_tail(path: Path, limit: int = 8000) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-80:])[-limit:]
    except OSError:
        return ""


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cache_file(kind: str, key: str, suffix: str) -> Path:
    return CACHE_ROOT / CACHE_VERSION / kind / f"{key}{suffix}"


def _cache_restore(cache_path: Path, target: Path) -> bool:
    if not cache_path.is_file():
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copy2(cache_path, target)
        return True
    except OSError:
        return False


def _cache_store(source: Path, cache_path: Path) -> None:
    if not source.is_file():
        return
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, cache_path)
    except OSError:
        pass


def _write_job_progress(job_dir: Path, payload: dict) -> None:
    path = job_dir / "out" / "tabula" / "progress.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _conversion_error_message(log: str, audio_mode: bool) -> str:
    lowered = log.lower()
    if "match rate" in lowered:
        match = re.search(
            r"match rate is ([\d.]+)%.*?min-match-rate ([\d.]+)%", log, re.IGNORECASE
        )
        if match:
            return (
                "The recording and MIDI only line up "
                f"{match.group(1)}% (needs {match.group(2)}%)."
            )
        return "The recording and MIDI do not line up."
    if audio_mode and ("audio" in lowered or "ffmpeg" in lowered):
        return "The recording could not be read."
    return "The tab could not be built from this take."


def _parse_capo(value: object) -> str:
    raw = str(value or "auto").strip().lower()
    if raw in {"auto", "off"}:
        return raw
    try:
        capo = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"Capo must be Auto, Off, or a number from 0 to {MAX_CAPO}."
        ) from exc
    if not 0 <= capo <= MAX_CAPO:
        raise ValueError(f"Capo must be Auto, Off, or a number from 0 to {MAX_CAPO}.")
    return str(capo)


def _validate_upload(
    upload: UploadFile | None,
    *,
    label: str,
    suffixes: set[str],
    max_mb: int,
) -> tuple[Path, str] | None:
    if upload is None:
        return None
    name = Path(upload.filename or "").name
    suffix = Path(name).suffix.lower()
    if suffix not in suffixes:
        if ".mid" in suffixes:
            raise ValueError(f"Choose a MIDI (.mid or .midi) file for the {label}.")
        raise ValueError(f"Choose an audio file for the {label}.")
    # Starlette records the part size while parsing; reject before copying when
    # the browser supplied a length.
    length = getattr(upload, "size", None)
    if length and length > max_mb * 1024 * 1024:
        raise ValueError(f"The {label} is larger than {max_mb} MB.")
    safe = _secure_filename(name) or f"{label}{suffix}"
    return Path(safe), suffix


def _secure_filename(name: str) -> str:
    """Reduce an uploaded file name to a safe basename."""
    name = name.replace("\\", "/").rsplit("/", 1)[-1]
    name = re.sub(r"[^A-Za-z0-9_. -]+", "", name)
    name = name.strip(" .")
    return name or ""


def _save_upload(upload: UploadFile, destination: Path) -> None:
    upload.file.seek(0)
    with destination.open("wb") as handle:
        shutil.copyfileobj(upload.file, handle)


class DownloadError(RuntimeError):
    """The link could not be downloaded."""


class DownloadUnavailable(DownloadError):
    """yt-dlp is not installed or link downloads are disabled."""


def _ytdlp_available() -> bool:
    return importlib.util.find_spec("yt_dlp") is not None


def _validate_url(raw: str) -> str:
    """Accept an http(s) link that does not point back into the local network."""
    value = str(raw or "").strip()
    if not value:
        raise ValueError("Paste a link to a recording.")
    if not ALLOW_URLS:
        raise ValueError("Link downloads are disabled on this server.")
    if len(value) > 2048:
        raise ValueError("That link is too long.")
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Paste an http:// or https:// link.")
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host:
        raise ValueError("That link is missing a host.")
    if host in {"localhost", "localhost.localdomain"} or host.endswith(".local"):
        raise ValueError("That link points to a local address.")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        address = None
    if address is not None:
        tailnet = ipaddress.ip_network("100.64.0.0/10")
        if (
            address.is_private
            or address.is_loopback
            or address.is_link_local
            or address.is_reserved
            or address.is_multicast
            or address.is_unspecified
            or address in tailnet
        ):
            raise ValueError("That link points to a local address.")
    if ALLOWED_URL_HOSTS and not any(
        host == allowed or host.endswith("." + allowed)
        for allowed in ALLOWED_URL_HOSTS
    ):
        raise ValueError(
            "That link's site is not supported. Paste a link from "
            + ", ".join(ALLOWED_URL_HOSTS[:4])
            + ("…" if len(ALLOWED_URL_HOSTS) > 4 else "")
            + "."
        )
    return value


def _download_audio(url: str, job_dir: Path) -> tuple[Path, str]:
    """Fetch the audio behind a link with yt-dlp and return (path, name)."""
    if not ALLOW_URLS:
        raise DownloadUnavailable("Link downloads are disabled on this server.")
    if not _ytdlp_available():
        raise DownloadUnavailable(
            "yt-dlp is not installed. Install it with `pip install yt-dlp`."
        )

    output_template = job_dir / "%(title).120B.%(ext)s"
    command = [
        PYTHON, "-m", "yt_dlp",
        "--no-playlist",
        "--no-progress",
        "--format", "bestaudio/best",
        "--output", str(output_template),
        "--print", "after_move:filepath",
        "--socket-timeout", "20",
        "--retries", "2",
        "--max-filesize", f"{MAX_AUDIO_MB}M",
        url,
    ]
    _write_job_progress(
        job_dir,
        {"stage": "download", "message": "Downloading audio from the link…", "tab": ""},
    )
    try:
        result = subprocess.run(
            command,
            cwd=str(REPO),
            text=True,
            capture_output=True,
            timeout=DOWNLOAD_TIMEOUT,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
    except subprocess.TimeoutExpired as exc:
        raise DownloadError(
            f"The download did not finish within {DOWNLOAD_TIMEOUT} seconds."
        ) from exc
    except OSError as exc:
        raise DownloadError(f"yt-dlp could not start: {exc}") from exc
    if result.returncode != 0:
        log = (result.stderr or result.stdout or "").strip()
        raise DownloadError(log[-2000:] or f"yt-dlp exited with {result.returncode}.")

    reported: list[Path] = []
    for line in result.stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        candidate = Path(stripped)
        if candidate.is_file() and candidate.is_relative_to(job_dir):
            reported.append(candidate)
    if reported:
        path = reported[-1]
    else:
        candidates = [
            path
            for path in job_dir.iterdir()
            if path.is_file() and not path.name.endswith((".part", ".ytdl"))
        ]
        if not candidates:
            log = (result.stderr or result.stdout or "").strip()
            raise DownloadError(
                log[-2000:] or "The link did not produce an audio file."
            )
        path = max(candidates, key=lambda item: item.stat().st_mtime)
    if not path.is_file() or path.stat().st_size == 0:
        raise DownloadError("The link produced an empty audio file.")
    if _size_mb(path) > MAX_AUDIO_MB:
        path.unlink(missing_ok=True)
        raise DownloadError(f"The linked audio is larger than {MAX_AUDIO_MB} MB.")
    return path, path.name


@app.get("/label")
def label_page(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="label.html",
        context={
            "max_audio_mb": MAX_AUDIO_MB,
            "max_midi_mb": MAX_MIDI_MB,
            "muscriptor_model": MUSCRIPTOR_MODEL,
            "label_root": str(LABEL_ROOT),
        },
    )


def _label_session_or_404(session_id: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{32}", session_id):
        raise HTTPException(status_code=404)
    if not (LABEL_ROOT / session_id).is_dir():
        raise HTTPException(status_code=404)


def _audio_duration(path: Path) -> float:
    try:
        import librosa

        return float(librosa.get_duration(path=str(path)))
    except Exception:
        return 0.0


@app.get("/api/label/sessions")
def label_list():
    return {"sessions": list_sessions()}


@app.post("/api/label/sessions")
def label_create(
    audio: UploadFile | None = File(None),
    midi: UploadFile | None = File(None),
):
    if audio is None or not audio.filename:
        return _error("Choose a recording to label.")
    try:
        validated = _validate_upload(
            audio,
            label="label audio",
            suffixes=AUDIO_SUFFIXES,
            max_mb=MAX_AUDIO_MB,
        )
        assert validated is not None
        audio_original, audio_suffix = validated
    except ValueError as exc:
        return _error(str(exc))

    midi_original = None
    if midi is not None and midi.filename:
        try:
            validated = _validate_upload(
                midi,
                label="label MIDI",
                suffixes=MIDI_SUFFIXES,
                max_mb=MAX_MIDI_MB,
            )
            if validated is not None:
                midi_original, _midi_suffix = validated
        except ValueError as exc:
            return _error(str(exc))

    session_id, directory = create_session()
    upload_path = directory / f"upload_audio{audio_suffix}"
    audio_path = directory / "audio.wav"
    midi_path = directory / "transcribed.mid"
    try:
        _save_upload(audio, upload_path)
        if not upload_path.stat().st_size:
            raise ValueError("That recording is empty.")
        normalized = _normalize_audio(upload_path, audio_path)
        if normalized != audio_path:
            shutil.copy2(normalized, audio_path)
        if midi_original is not None and midi is not None:
            _save_upload(midi, midi_path)
            source = "uploaded"
        else:
            _local_transcribe(audio_path, midi_path)
            source = "muscriptor"
        if not midi_path.is_file() or not midi_path.stat().st_size:
            raise ValueError("No MIDI transcription was produced.")
        payload = load_note_groups(
            midi_path,
            duration_s=_audio_duration(audio_path),
        )
        write_candidates(session_id, payload)
        note_count = sum(len(group.get("notes", [])) for group in payload["groups"])
        write_meta(
            session_id,
            {
                "original_name": audio_original.name,
                "midi_name": midi_original.name if midi_original else "transcribed.mid",
                "source": source,
                "model": MUSCRIPTOR_MODEL if source == "muscriptor" else None,
                "quantize": MUSCRIPTOR_QUANTIZE if source == "muscriptor" else None,
                "grid": MUSCRIPTOR_GRID if source == "muscriptor" else None,
                "duration": payload.get("duration"),
                "note_count": note_count,
                "dead_count": 0,
                "noise_count": 0,
                "ignore_count": 0,
                "reviewed": False,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
        )
    except MuscriptorUnavailable as exc:
        remove_session(session_id)
        return _error("Local MuScriptor is not available.", 500, str(exc))
    except Exception as exc:  # noqa: BLE001 - surfaced to the local UI
        remove_session(session_id)
        return _error(
            "The label session could not be created.", 500, str(exc)
        )
    finally:
        upload_path.unlink(missing_ok=True)

    return label_state(session_id)


@app.get("/api/label/sessions/{session_id}")
def label_get(session_id: str):
    _label_session_or_404(session_id)
    return label_state(session_id)


def _monitor_sample_dir() -> Path:
    """Cache monitor samples by SoundFont identity."""
    sf2 = Path(DEFAULT_SF2)
    try:
        stat = sf2.stat()
        signature = f"monitor-v2:{sf2.resolve()}:{stat.st_mtime_ns}:{stat.st_size}"
    except OSError:
        signature = f"monitor-v2:{sf2}:missing"
    digest = hashlib.sha1(signature.encode("utf-8")).hexdigest()[:12]
    return MONITOR_SAMPLE_ROOT / digest


def _monitor_sample_path(kind: str, pitch: int = 0) -> Path:
    directory = _monitor_sample_dir() / kind
    if kind == "dead":
        return directory / "dead.wav"
    return directory / f"{int(pitch)}.wav"


def _ensure_monitor_sample(kind: str, pitch: int = 0) -> Path:
    path = _monitor_sample_path(kind, pitch)
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}-{uuid.uuid4().hex}.wav")
    try:
        if kind == "dead":
            render_note_sample(
                45,
                tmp,
                program=28,
                duration=0.12,
                velocity=84,
                release_tail=0.12,
            )
        else:
            render_note_sample(
                int(pitch),
                tmp,
                program=24,
                duration=2.5,
                velocity=96,
                release_tail=0.35,
            )
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


_MONITOR_CACHE_HEADERS = {"Cache-Control": "public, max-age=31536000"}


@app.get("/api/monitor/samples/pitched/{pitch}.wav")
def monitor_pitched_sample(pitch: str):
    try:
        value = int(pitch)
    except ValueError as exc:
        raise HTTPException(status_code=404) from exc
    if value < 0 or value > 127:
        raise HTTPException(status_code=404)
    try:
        path = _ensure_monitor_sample("pitched", value)
    except Exception as exc:  # noqa: BLE001 - optional monitoring aid
        return _error("The MIDI monitor sample could not be rendered.", 500, str(exc))
    return FileResponse(
        path,
        media_type="audio/wav",
        headers=_MONITOR_CACHE_HEADERS,
    )


@app.get("/api/monitor/samples/dead.wav")
def monitor_dead_sample():
    try:
        path = _ensure_monitor_sample("dead")
    except Exception as exc:  # noqa: BLE001 - optional monitoring aid
        return _error("The dead-note monitor sample could not be rendered.", 500, str(exc))
    return FileResponse(
        path,
        media_type="audio/wav",
        headers=_MONITOR_CACHE_HEADERS,
    )


@app.get("/api/label/sessions/{session_id}/synth")
def label_synth(session_id: str):
    _label_session_or_404(session_id)
    directory = LABEL_ROOT / session_id
    midi_path = directory / "transcribed.mid"
    synth_path = directory / "synth.wav"
    if not midi_path.is_file():
        raise HTTPException(status_code=404)
    if not synth_path.is_file():
        try:
            render_midi_file_to_wav(midi_path, synth_path)
        except Exception as exc:  # noqa: BLE001 - optional monitoring aid
            return _error("The MIDI monitor track could not be rendered.", 500, str(exc))
    return FileResponse(synth_path, media_type="audio/wav")


@app.get("/api/label/sessions/{session_id}/audio")
def label_audio(session_id: str):
    _label_session_or_404(session_id)
    path = LABEL_ROOT / session_id / "audio.wav"
    if not path.is_file():
        raise HTTPException(status_code=404)
    return FileResponse(path, media_type="audio/wav")


@app.post("/api/label/sessions/{session_id}/labels")
async def label_append(session_id: str, request: Request):
    _label_session_or_404(session_id)
    try:
        payload = await request.json()
    except (ValueError, UnicodeDecodeError):
        payload = {}
    if not isinstance(payload, dict):
        return _error("labels must be a list.")
    raw = payload.get("labels")
    if raw is None:
        raw = [payload]
    if not isinstance(raw, list):
        return _error("labels must be a list.")
    records = [item for item in raw if isinstance(item, dict)]
    append_labels(session_id, records, op_id=uuid.uuid4().hex)
    state = label_state(session_id)
    meta = state.get("meta") or {}
    summary = state.get("summary") or {}
    meta["dead_count"] = int(summary.get("dead", 0))
    meta["noise_count"] = int(summary.get("noise", 0))
    meta["ignore_count"] = int(summary.get("ignore", 0))
    write_meta(session_id, meta)
    return state


@app.post("/api/label/sessions/{session_id}/reviewed")
async def label_reviewed(session_id: str, request: Request):
    _label_session_or_404(session_id)
    try:
        payload = await request.json()
    except (ValueError, UnicodeDecodeError):
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    mark_reviewed(session_id, bool(payload.get("reviewed", True)))
    return label_state(session_id)


@app.get("/api/label/sessions/{session_id}/labels.jsonl")
def label_export(session_id: str):
    _label_session_or_404(session_id)
    body = export_labels(session_id)
    return Response(
        content=body,
        media_type="application/x-ndjson",
        headers={
            "Content-Disposition": f'attachment; filename="{session_id}-labels.jsonl"'
        },
    )


@app.delete("/api/label/sessions/{session_id}")
def label_delete(session_id: str):
    _label_session_or_404(session_id)
    remove_session(session_id)
    return {"ok": True}


def _stitch_argv(
    stage: str,
    *,
    normalized_audio: Path | None,
    midi_path: Path,
    out_dir: Path,
    title: str = "",
    beam: int = 1,
    capo: str = "auto",
    force: bool = False,
    dead_threshold: float | None = None,
    strum: str = "normal",
) -> list[str]:
    """Argument list for one ``stitch_tab.py`` stage."""
    argv = [
        PYTHON, str(REPO / "scripts" / "stitch_tab.py"),
        "--audio", str(normalized_audio),
        "--midi", str(midi_path),
        "--out-dir", str(out_dir),
        "--stage", stage,
    ]
    if stage == "tab":
        argv += [
            "--checkpoint", str(CHECKPOINT),
            "--vocab", str(VOCAB),
            "--beam", str(beam),
            "--capo", capo,
            "--max-capo", str(MAX_CAPO),
        ]
        if force:
            argv.append("--force")
    elif stage == "provisional":
        argv += ["--title", title, "--capo", capo]
    elif stage == "stitch":
        argv += ["--title", title, "--width", "120", "--capo", capo]
        if DROP_NOISE:
            argv.append("--drop-noise")
        if dead_threshold is None:
            dead_threshold = DEAD_THRESHOLD
        if dead_threshold:
            argv += ["--dead-threshold", str(dead_threshold)]
        argv += ["--strum", strum]
    return argv


def _midi2tab_argv(
    midi_path: Path, out_dir: Path, *, beam: int, capo: str
) -> list[str]:
    return [
        PYTHON, str(REPO / "scripts" / "midi2tab.py"), str(midi_path),
        "--checkpoint", str(CHECKPOINT),
        "--vocab", str(VOCAB),
        "--out-dir", str(out_dir),
        "--beam", str(beam),
        "--max-fret", "6",
        "--capo", capo,
        "--max-capo", str(MAX_CAPO),
        "--width", "120",
        "--no-audio",
    ]


def _render_midi_audio(job_dir: Path, offset_sec: float) -> bool:
    """Render the tab's MIDI to ``midi.wav`` on the recording's timeline.

    ``offset_sec`` is the alignment's audio/MIDI offset (MIDI time = audio time
    + offset), so the render is shifted by ``-offset`` samples and a note lands
    exactly where the recording has it.  Returns False when it cannot render;
    the player then falls back to the recording alone.
    """
    final_mid = job_dir / "out" / "tabula" / "final.mid"
    if not final_mid.is_file():
        final_mid = job_dir / "out" / "final.mid"
    if not final_mid.is_file():
        return False
    target = job_dir / "midi.wav"
    try:
        import numpy as np
        import soundfile as sf

        # Render a copy that plays like the tab: downstroked chords strummed
        # low to high, dead notes as muted hits.  The downloadable MIDI is not
        # touched.
        import pretty_midi

        from tabfeatures.performance import (
            add_dead_notes,
            remove_notes,
            stagger_downstrokes,
        )

        pm = pretty_midi.PrettyMIDI(str(final_mid))
        out_dir = job_dir / "out"
        try:
            remove_notes(
                pm, json.loads((out_dir / "removed_notes.json").read_text(encoding="utf-8"))
            )
        except (OSError, ValueError):
            pass
        try:
            strums = json.loads((out_dir / "strums.json").read_text(encoding="utf-8"))
            stagger_downstrokes(pm, strums)
        except (OSError, ValueError):
            pass
        try:
            dead = json.loads((out_dir / "dead_notes.json").read_text(encoding="utf-8"))
            tab_report = json.loads(
                (job_dir / "out" / "tabula" / "report.json").read_text(encoding="utf-8")
            )
            add_dead_notes(pm, dead, capo=int(tab_report.get("capo", 0) or 0))
        except (OSError, ValueError):
            pass
        render_source = job_dir / "midi_render.mid"
        pm.write(str(render_source))
        try:
            render_midi_file_to_wav(render_source, target)
        finally:
            render_source.unlink(missing_ok=True)
        audio, rate = sf.read(str(target), dtype="float32")
        shift = int(round(-float(offset_sec) * rate))
        if shift > 0:
            pad = np.zeros((shift,) + audio.shape[1:], dtype=audio.dtype)
            audio = np.concatenate([pad, audio], axis=0)
        elif shift < 0:
            audio = audio[-shift:]
        sf.write(str(target), audio, rate, subtype="PCM_16")
        return True
    except Exception:  # noqa: BLE001 - the mixer is optional
        target.unlink(missing_ok=True)
        return False


def _build_job_result(
    *,
    job_dir: Path,
    job_id: str,
    title: str,
    audio_name: str | None,
    midi_name: str,
    audio_mode: bool,
    exported: dict,
    pipeline: dict | None,
    started: float,
) -> dict:
    """Read the artifacts, write report.json and return the API payload."""
    final_json = job_dir / "out" / "tabula" / "final.json"
    report_json = job_dir / "out" / "tabula" / "report.json"
    try:
        records = _load_notes(final_json)
        report = _load_json(report_json)
    except (OSError, ValueError) as exc:
        raise job_queue.JobFailed(
            "The conversion artifacts could not be read.", str(exc)
        ) from exc

    capo = int(report.get("capo", 0))
    summary = _summary(report, records, exported, pipeline)
    files = {
        "audio": audio_name,
        "midi": midi_name,
        "title": title,
    }
    report_payload = dict(report)
    report_payload["summary"] = summary
    report_payload["files"] = files
    if pipeline is not None:
        report_payload["pipeline"] = pipeline
    try:
        (job_dir / "report.json").write_text(
            json.dumps(report_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        raise job_queue.JobFailed(
            "The job report could not be written.", str(exc)
        ) from exc

    elapsed = round(time.time() - started, 1)
    base = f"/api/jobs/{job_id}"
    urls = {
        "gp5": f"{base}/score.gp5",
        "midi": f"{base}/final.mid",
        "tab": f"{base}/final_tab.txt",
        "report": f"{base}/report.json",
    }
    playback = None
    if audio_mode:
        urls["audio"] = f"{base}/source.wav"
        alignment = (pipeline or {}).get("alignment") or {}
        offset = float(alignment.get("applied_offset_sec") or 0.0)
        if _render_midi_audio(job_dir, offset):
            urls["midi_audio"] = f"{base}/midi.wav"
            playback = {
                "audio": urls["audio"],
                "midi": urls["midi_audio"],
                "lead": float(exported.get("trimmed_lead_seconds") or 0.0),
            }
    result = {
        "id": job_id,
        "title": title,
        "capo": capo,
        "elapsed": elapsed,
        "files": files,
        "summary": summary,
        "urls": urls,
    }
    if playback:
        result["playback"] = playback
        try:
            stored = json.loads((job_dir / "report.json").read_text(encoding="utf-8"))
            stored["playback"] = playback
            (job_dir / "report.json").write_text(
                json.dumps(stored, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        except (OSError, ValueError):
            pass
    return result


def _convert_job(
    *,
    job_id: str,
    job_dir: Path,
    out_dir: Path,
    midi_path: Path,
    audio_path: Path | None,
    normalized_audio: Path | None,
    audio_mode: bool,
    has_audio: bool,
    has_midi: bool,
    link: str,
    audio_name: str | None,
    midi_original_name: str | None,
    capo: str,
    guitar: str,
    beam: int,
    quantize: bool,
    quantize_grid: int,
    dead_threshold: float | None,
    strum: str = "normal",
) -> dict:
    """Run one accepted take; return the result payload or raise ``JobFailed``.

    The uploads are already saved and the job directory exists, so failures
    here leave ``out/status.json`` behind for the polling UI.
    """
    detect_proc: subprocess.Popen | None = None
    detect_log = None
    detect_cache: Path | None = None
    detect_cached = False
    audio_digest = ""
    midi_cache: Path | None = None
    if audio_mode:
        assert normalized_audio is not None
    try:
        if audio_mode:
            if has_audio:
                source_audio = audio_path
            else:
                source_audio, audio_name = _download_audio(link, job_dir)
            normalized_audio = _normalize_audio(source_audio, normalized_audio)
            audio_digest = _file_digest(normalized_audio)
            detect_signature = (
                f"{CACHE_VERSION}:{audio_digest}:"
                "sr=22050:delta=0.05:wait=2:before=0.03:after=0.18"
            )
            detect_key = hashlib.sha1(detect_signature.encode("utf-8")).hexdigest()
            detect_cache = _cache_file("audio_events", detect_key, ".json")
            if _cache_restore(detect_cache, out_dir / "audio_events.json"):
                detect_cached = True
            else:
                detect_log = (job_dir / "detect.log").open("w", encoding="utf-8")
                detect_proc = subprocess.Popen(
                    _stitch_argv(
                        "detect",
                        normalized_audio=normalized_audio,
                        midi_path=midi_path,
                        out_dir=out_dir,
                    ),
                    cwd=str(REPO),
                    stdout=detect_log,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
            _write_job_progress(
                job_dir,
                {
                    "stage": "audio",
                    "message": (
                        "Using cached audio analysis…"
                        if detect_cached
                        else (
                            "Detecting note attacks…"
                            if has_midi
                            else "Transcribing with MuScriptor and detecting note attacks…"
                        )
                    ),
                    "tab": "",
                },
            )
        if not has_midi:
            midi_signature = (
                f"{CACHE_VERSION}:{audio_digest}:{MUSCRIPTOR_MODEL}:"
                f"instrument={_guitar_instrument(guitar)}:"
                f"quantize={int(quantize)}:grid={quantize_grid}"
            )
            midi_key = hashlib.sha1(midi_signature.encode("utf-8")).hexdigest()
            midi_cache = _cache_file("muscriptor", midi_key, ".mid")
            if not _cache_restore(midi_cache, midi_path):
                try:
                    _local_transcribe(
                        normalized_audio,
                        midi_path,
                        guitar=guitar,
                        quantize=quantize,
                        grid=quantize_grid,
                        on_fallback=lambda _device: _write_job_progress(
                            job_dir,
                            {
                                "stage": "transcribe",
                                "device": "cpu",
                                "message": (
                                    "The GPU is busy, so MuScriptor is "
                                    "transcribing on the CPU. This is slower."
                                ),
                                "tab": "",
                            },
                        ),
                    )
                except MuscriptorUnavailable as exc:
                    raise MuscriptorUnavailable(str(exc)) from exc
                except RuntimeError as exc:
                    raise RuntimeError(f"MuScriptor transcription failed: {exc}") from exc
                _cache_store(midi_path, midi_cache)
        # MuScriptor writes its notes shifted forward so bar 1 lands on tick 0
        # and records the shift in a marker.  Fold it in once, for both a fresh
        # transcription and an uploaded MIDI, so the tab opens on the
        # recording's timeline instead of a phantom silent bar.
        normalise_bar_offset(midi_path)
    except MuscriptorUnavailable as exc:
        _stop_process(detect_proc)
        if detect_log is not None:
            detect_log.close()
        raise job_queue.JobFailed("Local MuScriptor is not available.", str(exc)) from exc
    except DownloadUnavailable as exc:
        _stop_process(detect_proc)
        if detect_log is not None:
            detect_log.close()
        raise job_queue.JobFailed("Link downloads are not available.", str(exc)) from exc
    except DownloadError as exc:
        _stop_process(detect_proc)
        if detect_log is not None:
            detect_log.close()
        raise job_queue.JobFailed("The link could not be downloaded.", str(exc)) from exc
    except (OSError, ValueError, RuntimeError) as exc:
        _stop_process(detect_proc)
        if detect_log is not None:
            detect_log.close()
        raise job_queue.JobFailed(
            str(exc) or "The upload could not be saved."
        ) from exc
    except Exception as exc:  # noqa: BLE001 - surfaced as a local error
        _stop_process(detect_proc)
        if detect_log is not None:
            detect_log.close()
        raise job_queue.JobFailed("The upload could not be saved.", str(exc)) from exc

    if midi_original_name:
        midi_name = midi_original_name
    elif audio_name:
        midi_name = f"{Path(audio_name).stem}.mid"
    else:
        midi_name = "transcribed.mid"
    title = Path(audio_name or midi_name).stem or "Untitled take"
    started = time.time()

    tab_proc: subprocess.Popen | None = None
    tab_log = None
    if audio_mode:
        tab_log = (job_dir / "tab.log").open("w", encoding="utf-8")
        tab_proc = subprocess.Popen(
            _stitch_argv(
                "tab",
                normalized_audio=normalized_audio,
                midi_path=midi_path,
                out_dir=out_dir,
                beam=beam,
                capo=capo,
                force=True,
            ),
            cwd=str(REPO),
            stdout=tab_log,
            stderr=subprocess.STDOUT,
            text=True,
        )
        # Wait for the tab decoder first.  The draft score can be published
        # while the audio onset detector is still running.
        try:
            tab_rc = tab_proc.wait(timeout=CONVERT_TIMEOUT)
        except subprocess.TimeoutExpired as exc:
            _stop_process(detect_proc)
            _stop_process(tab_proc)
            if detect_log is not None and not detect_log.closed:
                detect_log.close()
            if tab_log is not None:
                tab_log.close()
            raise job_queue.JobFailed(
                "The conversion timed out.",
                f"The take did not finish within {CONVERT_TIMEOUT} seconds.",
            ) from exc
        finally:
            if tab_log is not None and not tab_log.closed:
                tab_log.close()
        if tab_rc != 0:
            _stop_process(detect_proc)
            if detect_log is not None and not detect_log.closed:
                detect_log.close()
            log = _log_tail(job_dir / "tab.log")
            raise job_queue.JobFailed(
                "The tab could not be built.", log or f"Exit code {tab_rc}"
            )

        try:
            progress_path = out_dir / "tabula" / "progress.json"
            progress = _load_json(progress_path) if progress_path.is_file() else {}
            if isinstance(progress, dict):
                progress["duration"] = round(float(_audio_duration(normalized_audio)), 3)
                _write_job_progress(job_dir, progress)
        except Exception:  # noqa: BLE001 - draft metadata is optional
            pass

        preview_log = (job_dir / "preview.log").open("w", encoding="utf-8")
        try:
            subprocess.run(
                _stitch_argv(
                    "provisional",
                    normalized_audio=normalized_audio,
                    midi_path=midi_path,
                    out_dir=out_dir,
                    title=title,
                    capo=capo,
                ),
                cwd=str(REPO),
                stdout=preview_log,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=CONVERT_TIMEOUT,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
        finally:
            preview_log.close()

        # Only now wait for the audio detector; the draft score is already
        # available in progress.json.
        if detect_cached:
            detect_rc = 0
        else:
            try:
                detect_rc = detect_proc.wait(timeout=CONVERT_TIMEOUT) if detect_proc else 1
            except subprocess.TimeoutExpired as exc:
                _stop_process(detect_proc)
                if detect_log is not None and not detect_log.closed:
                    detect_log.close()
                raise job_queue.JobFailed(
                    "The conversion timed out.",
                    f"The take did not finish within {CONVERT_TIMEOUT} seconds.",
                ) from exc
            finally:
                if detect_log is not None and not detect_log.closed:
                    detect_log.close()
        if detect_rc != 0:
            log = _log_tail(job_dir / "detect.log")
            raise job_queue.JobFailed(
                "Audio analysis failed.", log or f"Exit code {detect_rc}"
            )
        if detect_cache is not None and not detect_cached:
            _cache_store(out_dir / "audio_events.json", detect_cache)

        align_log = (job_dir / "align.log").open("w", encoding="utf-8")
        try:
            align_result = subprocess.run(
                _stitch_argv(
                    "align",
                    normalized_audio=normalized_audio,
                    midi_path=midi_path,
                    out_dir=out_dir,
                ),
                cwd=str(REPO),
                stdout=align_log,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=CONVERT_TIMEOUT,
            )
        except subprocess.TimeoutExpired as exc:
            align_log.close()
            raise job_queue.JobFailed(
                "The conversion timed out.",
                f"The take did not finish within {CONVERT_TIMEOUT} seconds.",
            ) from exc
        finally:
            if not align_log.closed:
                align_log.close()
        if align_result.returncode != 0:
            log = _log_tail(job_dir / "align.log")
            raise job_queue.JobFailed(
                "Audio/MIDI alignment failed.",
                log or f"Exit code {align_result.returncode}",
            )

        stitch_log = (job_dir / "stitch.log").open("w", encoding="utf-8")
        try:
            result = subprocess.run(
                _stitch_argv(
                    "stitch",
                    normalized_audio=normalized_audio,
                    midi_path=midi_path,
                    out_dir=out_dir,
                    title=title,
                    capo=capo,
                    dead_threshold=dead_threshold,
                    strum=strum,
                ),
                cwd=str(REPO),
                stdout=stitch_log,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=CONVERT_TIMEOUT,
            )
        except subprocess.TimeoutExpired as exc:
            stitch_log.close()
            raise job_queue.JobFailed(
                "The conversion timed out.",
                f"The take did not finish within {CONVERT_TIMEOUT} seconds.",
            ) from exc
        finally:
            if not stitch_log.closed:
                stitch_log.close()
    else:
        command = _midi2tab_argv(midi_path, out_dir, beam=beam, capo=capo)
        try:
            result = _run_conversion(command)
        except subprocess.TimeoutExpired as exc:
            raise job_queue.JobFailed(
                "The conversion timed out.",
                f"The take did not finish within {CONVERT_TIMEOUT} seconds.",
            ) from exc
        except OSError as exc:
            raise job_queue.JobFailed(
                "The conversion process could not start.", str(exc)
            ) from exc

    if result.returncode != 0:
        log = (result.stderr or "") + ("\n" + result.stdout if result.stdout else "")
        if audio_mode:
            # The audio path redirects the child's output to stitch.log, so
            # ``result.stdout`` is empty. Read the real message from the file,
            # otherwise every stitch failure shows a bare "Exit code 1".
            tail = _log_tail(job_dir / "stitch.log")
            if tail:
                log = f"{log}\n{tail}" if log.strip() else tail
        log = log[-8000:].strip() or f"Exit code {result.returncode}"
        raise job_queue.JobFailed(_conversion_error_message(log, audio_mode), log)

    pipeline = None
    if audio_mode:
        final_json = out_dir / "tabula" / "final.json"
        report_json = out_dir / "tabula" / "report.json"
        final_mid = out_dir / "tabula" / "final.mid"
        gp5_path = out_dir / "song.gp5"
        tab_path = out_dir / "tab_with_features.txt"
        pipeline_path = out_dir / "pipeline_report.json"
        required = (final_json, report_json, final_mid, gp5_path, tab_path, pipeline_path)
        missing = [str(path.name) for path in required if not path.exists()]
        if missing:
            raise job_queue.JobFailed(
                "The conversion finished without its expected artifacts.",
                f"Missing: {', '.join(missing)} in {out_dir}",
            )
        try:
            pipeline = _load_json(pipeline_path)
            exported = pipeline.get("gp5") or {}
        except (OSError, ValueError) as exc:
            raise job_queue.JobFailed(
                "The pipeline report could not be read.", str(exc)
            ) from exc
    else:
        final_json = out_dir / "final.json"
        report_json = out_dir / "report.json"
        final_mid = out_dir / "final.mid"
        tab_path = out_dir / "final_tab.txt"
        gp5_path = job_dir / "score.gp5"
        if not final_json.exists() or not report_json.exists() or not final_mid.exists():
            raise job_queue.JobFailed(
                "The conversion finished without its expected artifacts.",
                f"Missing one of final.json, report.json, final.mid in {out_dir}",
            )
        try:
            records = _load_notes(final_json)
            report = _load_json(report_json)
            exported = build_legacy_gp5(
                records,
                final_mid,
                gp5_path,
                capo=int(report.get("capo", 0)),
                title=title,
            )
        except Exception as exc:  # noqa: BLE001 - surface a useful local error
            raise job_queue.JobFailed(
                "The Guitar Pro tab could not be written.", str(exc)
            ) from exc

    return _build_job_result(
        job_dir=job_dir,
        job_id=job_id,
        title=title,
        audio_name=audio_name,
        midi_name=midi_name,
        audio_mode=audio_mode,
        exported=exported,
        pipeline=pipeline,
        started=started,
    )


@app.post("/api/convert")
def convert(
    request: Request,
    midi: UploadFile | None = File(None),
    file: UploadFile | None = File(None),
    audio: UploadFile | None = File(None),
    url: str = Form(""),
    capo: str = Form("auto"),
    guitar: str = Form("acoustic"),
    fast: str = Form("1"),
    beam: str = Form(""),
    quantize: str = Form("off"),
    dead_threshold: str = Form(""),
    strum: str = Form("normal"),
    job_id: str = Form(""),
):
    if not CHECKPOINT.exists():
        return _error(
            "The tab model checkpoint is missing.",
            500,
            f"Expected: {CHECKPOINT}",
        )
    if not VOCAB.exists():
        return _error(
            "The tab model vocabulary is missing.",
            500,
            f"Expected: {VOCAB}",
        )

    midi_upload = midi if (midi is not None and midi.filename) else file
    audio_upload = audio
    link = ""
    try:
        capo = _parse_capo(capo)
        guitar = _parse_guitar(guitar)
        if str(beam or "").strip():
            beam_size = _parse_beam(beam)
        else:
            # Older clients only sent the "fast draft" checkbox.
            fast_mode = str(fast or "1").strip().lower() in {
                "1", "true", "on", "yes"
            }
            beam_size = 1 if fast_mode else 4
        quantize_enabled, quantize_grid = _parse_quantize(quantize)
        dead_threshold_value = _parse_dead_threshold(dead_threshold)
        strum_value = _parse_strum(strum)
        if str(url or "").strip():
            link = _validate_url(url)
    except ValueError as exc:
        return _error(str(exc))

    has_midi = bool(midi_upload and midi_upload.filename)
    has_audio = bool(audio_upload and audio_upload.filename)
    has_link = bool(link) and not has_audio
    if not has_midi and not has_audio and not has_link:
        return _error("Choose a recording, a MIDI transcription, or paste a link.")

    midi_original = None
    midi_suffix = ".mid"
    if has_midi:
        try:
            validated = _validate_upload(
                midi_upload,
                label="MIDI transcription",
                suffixes=MIDI_SUFFIXES,
                max_mb=MAX_MIDI_MB,
            )
            assert validated is not None
            midi_original, midi_suffix = validated
        except ValueError as exc:
            return _error(str(exc))

    audio_mode = has_audio or has_link
    audio_original = None
    audio_suffix = ""
    if has_audio:
        try:
            validated = _validate_upload(
                audio_upload,
                label="source recording",
                suffixes=AUDIO_SUFFIXES,
                max_mb=MAX_AUDIO_MB,
            )
            assert validated is not None
            audio_original, audio_suffix = validated
        except ValueError as exc:
            return _error(str(exc))

    requested_job = str(job_id or "").strip()
    if requested_job:
        if not re.fullmatch(r"[0-9a-f]{32}", requested_job):
            return _error("The job id is invalid.")
        if (JOBS / requested_job).exists():
            return _error("That job id is already in use.")
        job_id = requested_job
    else:
        job_id = uuid.uuid4().hex

    client = _client_ip(request)
    blocked = BUDGET.blocked(client)
    if blocked:
        return _rate_limited(blocked)

    job_dir = JOBS / job_id
    out_dir = job_dir / "out"
    try:
        job_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        return _error("That job id is already in use.")
    _write_job_progress(
        job_dir,
        {
            "stage": "download" if has_link else "transcribe",
            "message": (
                "Preparing the uploaded MIDI…"
                if has_midi
                else (
                    "Downloading audio from the link…"
                    if has_link
                    else "Transcribing the recording with MuScriptor…"
                )
            ),
            "tab": "",
        },
    )

    midi_path = job_dir / "transcribed.mid"
    audio_path: Path | None = None
    normalized_audio: Path | None = None
    audio_name = None
    if has_audio:
        audio_name = audio_original.name if audio_original else f"recording{audio_suffix}"
        audio_path = job_dir / f"upload_audio{audio_suffix}"
    if audio_mode:
        normalized_audio = job_dir / "source.wav"

    # The multipart spool is closed once the response is sent, so the files
    # have to reach the job directory before the job is handed to the worker.
    try:
        if has_audio:
            _save_upload(audio_upload, audio_path)
            if audio_path.stat().st_size == 0:
                raise ValueError("That recording is empty.")
            if _size_mb(audio_path) > MAX_AUDIO_MB:
                raise ValueError(f"The source recording is larger than {MAX_AUDIO_MB} MB.")
        if has_midi:
            _save_upload(midi_upload, midi_path)
            if midi_path.stat().st_size == 0:
                raise ValueError("That MIDI file is empty.")
            if _size_mb(midi_path) > MAX_MIDI_MB:
                raise ValueError(f"The MIDI transcription is larger than {MAX_MIDI_MB} MB.")
    except (OSError, ValueError) as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        return _error(str(exc) or "The upload could not be saved.", 400)
    except Exception as exc:  # noqa: BLE001 - surfaced as a local error
        shutil.rmtree(job_dir, ignore_errors=True)
        return _error("The upload could not be saved.", 500, str(exc))

    def run() -> dict:
        return _convert_job(
            job_id=job_id,
            job_dir=job_dir,
            out_dir=out_dir,
            midi_path=midi_path,
            audio_path=audio_path,
            normalized_audio=normalized_audio,
            audio_mode=audio_mode,
            has_audio=has_audio,
            has_midi=has_midi,
            link=link,
            audio_name=audio_name,
            midi_original_name=midi_original.name if midi_original else None,
            capo=capo,
            guitar=guitar,
            beam=beam_size,
            quantize=quantize_enabled,
            quantize_grid=quantize_grid,
            dead_threshold=dead_threshold_value,
            strum=strum_value,
        )

    try:
        status = QUEUE.submit(job_id, job_dir, run)
    except job_queue.QueueFull:
        shutil.rmtree(job_dir, ignore_errors=True)
        return _rate_limited("The tab queue is full. Try again in a minute.")
    BUDGET.consume(client)
    # A take that finished before this response was built still reports the
    # accepted state; its poll already carries the result.
    state = status["state"]
    if state not in {job_queue.QUEUED, job_queue.RUNNING}:
        state = job_queue.RUNNING
    position = status["queue_position"]
    return JSONResponse(
        {
            "id": job_id,
            "state": state,
            "queue_position": position if isinstance(position, int) else 0,
            "poll": f"/api/jobs/{job_id}/status.json",
        },
        status_code=202,
    )


@app.get("/api/jobs/{job_id}/status.json")
def job_status(job_id: str):
    if not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise HTTPException(status_code=404)
    payload = QUEUE.status(job_id)
    if payload is None:
        payload = job_queue.read_status(JOBS / job_id)
    if payload is None:
        raise HTTPException(status_code=404)
    return {
        "id": payload.get("id", job_id),
        "state": payload.get("state", job_queue.ERROR),
        "queue_position": payload.get("queue_position"),
        "eta_seconds": payload.get("eta_seconds"),
        "message": payload.get("message", ""),
        "result": payload.get("result"),
        "error": payload.get("error"),
        "detail": payload.get("detail"),
    }


# Each logical file name can resolve to a new-pipeline artifact or a legacy
# MIDI-only job. The first existing path wins.
_ALLOWED_FILES = {
    "score.gp5": (("score.gp5", "out/song.gp5"), "application/x-guitar-pro"),
    "final.mid": (("out/final.mid", "out/tabula/final.mid"), "audio/midi"),
    "final_tab.txt": (("out/final_tab.txt", "out/tab_with_features.txt"), "text/plain; charset=utf-8"),
    "report.json": (("report.json", "out/report.json"), "application/json"),
    "upload.mid": (("transcribed.mid", "transcribed.midi", "upload.mid"), "audio/midi"),
    "source.wav": (("source.wav",), "audio/wav"),
    "midi.wav": (("midi.wav",), "audio/wav"),
    "progress.json": (("out/tabula/progress.json",), "application/json"),
    "provisional.gp5": (("out/provisional.gp5",), "application/x-guitar-pro"),
}


@app.get("/api/jobs/{job_id}/{name}")
def job_file(job_id: str, name: str):
    if not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise HTTPException(status_code=404)
    allowed = _ALLOWED_FILES.get(name)
    if allowed is None:
        raise HTTPException(status_code=404)
    relative_names, mime = allowed
    job_dir = JOBS / job_id
    for relative in relative_names:
        path = job_dir / relative
        if path.is_file():
            return FileResponse(
                path,
                media_type=mime,
                filename=None if name == "score.gp5" else name,
            )
    raise HTTPException(status_code=404)


def _rewrite_gp5_title(job_dir: Path, title: str) -> None:
    """Keep the sheet's own title in sync with the take title.

    Both the legacy root file and the audio pipeline's out/song.gp5 are updated
    in place.  A title change must never break the take, so failures are
    swallowed: the report still carries the new name.
    """
    for gp5_path in (job_dir / "score.gp5", job_dir / "out" / "song.gp5"):
        if not gp5_path.is_file():
            continue
        try:
            song = guitarpro.parse(str(gp5_path))
            # GP5 strings are length-prefixed bytes: a non-ASCII title (such as
            # the full-width bar in a YouTube title) corrupts the file, so the
            # sheet gets an ASCII version while the take keeps its real name.
            ascii_title = "".join(ch if 32 <= ord(ch) < 127 else " " for ch in title)
            song.title = " ".join(ascii_title.split())[:80] or "Untitled"
            candidate = gp5_path.with_name(gp5_path.name + ".tmp")
            guitarpro.write(song, str(candidate), version=(5, 1, 0))
            guitarpro.parse(str(candidate))  # only replace a file that reads back
            candidate.replace(gp5_path)
        except Exception:  # noqa: BLE001 - cosmetic, never fatal
            try:
                gp5_path.with_name(gp5_path.name + ".tmp").unlink(missing_ok=True)
            except OSError:
                pass


@app.patch("/api/jobs/{job_id}/title")
async def job_set_title(job_id: str, request: Request):
    if not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise HTTPException(status_code=404)
    job_dir = JOBS / job_id
    report_path = job_dir / "report.json"
    if not report_path.is_file():
        raise HTTPException(status_code=404)
    try:
        payload = await request.json()
    except Exception:
        return _error("The title could not be read.")
    title = " ".join(str((payload or {}).get("title") or "").split())
    if not title:
        return _error("Give the take a title.")
    if len(title) > 80:
        return _error("Keep the title under 80 characters.")
    try:
        report = _load_json(report_path)
    except (OSError, ValueError) as exc:
        return _error("The take report could not be read.", 500, str(exc))
    report["title"] = title
    files = report.get("files")
    if not isinstance(files, dict):
        files = {}
    files["title"] = title
    report["files"] = files
    summary = report.get("summary")
    if isinstance(summary, dict):
        exported = summary.get("exported")
        if isinstance(exported, dict) and "title" in exported:
            exported["title"] = title
    try:
        tmp = report_path.with_name(".report.json.tmp")
        tmp.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        tmp.replace(report_path)
    except OSError as exc:
        return _error("The title could not be saved.", 500, str(exc))
    _rewrite_gp5_title(job_dir, title)
    return {"id": job_id, "title": title}


# The dead-note labeller is a private tool: it only answers requests from the
# tailnet, the LAN or the loopback interface, never through the public tunnel.
_PRIVATE_NETWORKS = tuple(
    ipaddress.ip_network(value)
    for value in (
        "127.0.0.0/8",
        "10.0.0.0/8",
        "172.16.0.0/12",
        "192.168.0.0/16",
        "100.64.0.0/10",  # tailscale CGNAT
        "169.254.0.0/16",
        "::1/128",
        "fc00::/7",
        "fe80::/10",
    )
)


def _is_private_client(ip: str) -> bool:
    try:
        address = ipaddress.ip_address(str(ip).split("%")[0])
    except ValueError:
        return False
    if address.version == 6 and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    return any(
        address in network
        for network in _PRIVATE_NETWORKS
        if network.version == address.version
    )


@app.middleware("http")
async def _labeller_local_only(request: Request, call_next):
    path = request.url.path
    if (
        path == "/label"
        or path.startswith("/label/")
        or path.startswith("/api/label/")
        or path.startswith("/api/monitor/")
    ) and not _is_private_client(_client_ip(request)):
        return PlainTextResponse("Not found", status_code=404)
    return await call_next(request)


@app.middleware("http")
async def _limit_upload_size(request: Request, call_next):
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > MAX_UPLOAD_MB * 1024 * 1024:
        return _error(
            f"That take is larger than the {MAX_UPLOAD_MB} MB upload limit. "
            f"Keep the recording under {MAX_AUDIO_MB} MB and the MIDI under "
            f"{MAX_MIDI_MB} MB.",
            413,
        )
    return await call_next(request)


@app.exception_handler(StarletteHTTPException)
async def _http_exception(request: Request, exc: StarletteHTTPException):
    if exc.status_code == 404:
        if request.url.path.startswith("/api/"):
            return JSONResponse({"error": "Not found."}, status_code=404)
        return PlainTextResponse("Not found", status_code=404)
    if request.url.path.startswith("/api/"):
        return JSONResponse({"error": str(exc.detail)}, status_code=exc.status_code)
    return PlainTextResponse(str(exc.detail), status_code=exc.status_code)


app.mount("/static", StaticFiles(directory=str(WEB / "static")), name="static")


def _tailscale_ip() -> str | None:
    """Return this machine's Tailscale IPv4 address, if Tailscale is running."""
    exe = shutil.which("tailscale")
    if exe is None:
        return None
    try:
        result = subprocess.run(
            [exe, "ip", "-4"],
            text=True,
            capture_output=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    for line in result.stdout.splitlines():
        address = line.strip()
        if address:
            return address
    return None


def _tailscale_dns() -> str | None:
    """Return the MagicDNS name for this node, if available."""
    exe = shutil.which("tailscale")
    if exe is None:
        return None
    try:
        result = subprocess.run(
            [exe, "status", "--json"],
            text=True,
            capture_output=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    try:
        payload = json.loads(result.stdout)
    except ValueError:
        return None
    name = (payload.get("Self") or {}).get("DNSName") or ""
    return name.rstrip(".") or None


def _resolve_host(value: str) -> str:
    if value in {"auto", "tailnet", "tailscale"}:
        return _tailscale_ip() or "127.0.0.1"
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description="Local audio + MIDI to tab web app")
    parser.add_argument(
        "--host",
        default=os.environ.get("TABULA_HOST", "auto"),
        help=(
            "interface to bind (default: auto — the Tailscale IPv4 address when "
            "Tailscale is running, else 127.0.0.1; use 0.0.0.0 for all interfaces)"
        ),
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("TABULA_PORT", "8000")),
    )
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    host = _resolve_host(args.host)
    dns = _tailscale_dns()
    print("Tabula web app")
    if host in {"0.0.0.0", "::"}:
        print(f"  Local:   http://{socket.gethostname()}:{args.port}")
    else:
        print(f"  Local:   http://{host}:{args.port}")
    if host.startswith("100.") and dns:
        print(f"  Tailnet: http://{dns}:{args.port}")
    print(
        f"  API:     http://{host}:{args.port}"
        + ("" if PUBLIC else "/api/docs")
    )
    print(f"  Checkpoint: {CHECKPOINT}")
    print(f"  Vocab:      {VOCAB}")
    if not CHECKPOINT.exists() or not VOCAB.exists():
        print("WARNING: checkpoint or vocabulary is missing; conversions will fail.")
    uvicorn.run(
        app,
        host=host,
        port=args.port,
        log_level="debug" if args.debug else "info",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
