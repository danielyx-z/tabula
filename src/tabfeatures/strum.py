"""Downstroke detection from the recording.

MuScriptor writes every note of a chord at the same instant, so the strum
cannot come from the MIDI; it has to come from the audio.  When a chord is
strummed, its strings start a few milliseconds apart, and a downstroke reaches
the thick (low) strings first and the thin (high) ones last.

For each chord of three or more notes, the short-time spectrum around the
attack is examined.  Every frequency bin gets an onset time (the flux-weighted
mean time of its energy increase), and those times are regressed against
log-frequency.  A cascade that climbs from low to high pitch gives a clearly
positive, well-correlated slope: marked as a downstroke.

What this deliberately does *not* do is mark upstrokes.  Measured on rendered
nylon-guitar chords, a block chord already has a small positive slope (low
strings speak slowly), a downstroke a large one, and an upstroke lands between
the two, so up and block cannot be separated reliably from one recording.
A wrong arrow is worse than none, so only a clear low-to-high cascade is
marked.  Measured on those renders: a 20-30 ms cascade is found about 85% of the
time, a 10 ms one rarely, and block chords and upstrokes were never marked.
"""

from __future__ import annotations

import numpy as np

MIN_NOTES = 3
PRE = 0.05            # seconds before the expected attack
POST = 0.14           # seconds after it
N_FFT = 512
HOP = 32
FMIN = 150.0
FMAX = 3500.0
MIN_SLOPE = 0.0072    # seconds per octave of pitch
MIN_CORRELATION = 0.58
MIN_BINS = 6


def cascade(audio: np.ndarray, sr: int, when: float) -> tuple[float, float] | None:
    """``(correlation, slope seconds/octave)`` of onset time vs frequency."""
    import librosa

    start = max(0, int(round((when - PRE) * sr)))
    stop = min(len(audio), int(round((when + POST) * sr)))
    segment = audio[start:stop]
    if len(segment) < N_FFT * 2:
        return None
    spectrum = np.abs(librosa.stft(segment, n_fft=N_FFT, hop_length=HOP, center=True))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    band = (freqs >= FMIN) & (freqs <= FMAX)
    spectrum, freqs = spectrum[band], freqs[band]
    compressed = np.log1p(spectrum * 50.0)
    flux = np.maximum(0.0, np.diff(compressed, axis=1))
    times = (np.arange(flux.shape[1]) + 0.5) * HOP / sr
    weight = flux.sum(axis=1)
    if weight.sum() <= 0:
        return None
    onset = (flux * times).sum(axis=1) / np.maximum(weight, 1e-9)
    keep = weight > 0.25 * np.percentile(weight, 90)
    if keep.sum() < MIN_BINS:
        return None
    x = np.log2(freqs[keep])
    t = onset[keep]
    w = weight[keep]
    mx, mt = np.average(x, weights=w), np.average(t, weights=w)
    cov = np.average((x - mx) * (t - mt), weights=w)
    vx = np.average((x - mx) ** 2, weights=w)
    vt = np.average((t - mt) ** 2, weights=w)
    if vx <= 0 or vt <= 0:
        return None
    return float(cov / np.sqrt(vx * vt)), float(cov / vx)


def is_downstroke(audio: np.ndarray, sr: int, when: float, notes: int) -> dict | None:
    if notes < MIN_NOTES:
        return None
    result = cascade(audio, sr, when)
    if result is None:
        return None
    correlation, slope = result
    if slope >= MIN_SLOPE and correlation >= MIN_CORRELATION:
        return {
            "direction": "down",
            "correlation": round(correlation, 3),
            "slope_ms_per_octave": round(slope * 1000.0, 2),
        }
    return None


def detect_strums(
    audio_path: str,
    chords: list[tuple[float, int]],
    sr: int = 22050,
) -> dict[int, dict]:
    """``{index into chords: info}`` for chords that are clear downstrokes.

    ``chords`` is a list of ``(attack time in the recording, note count)``.
    """
    import librosa

    audio, _ = librosa.load(audio_path, sr=sr, mono=True)
    out: dict[int, dict] = {}
    for index, (when, count) in enumerate(chords):
        info = is_downstroke(audio, sr, when, count)
        if info:
            out[index] = info
    return out
