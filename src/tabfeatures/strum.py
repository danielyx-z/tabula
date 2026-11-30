"""Downstroke detection from the recording.

MuScriptor writes every note of a chord at the same instant, so the strum
cannot come from the MIDI; it has to come from the audio.  When a chord is
strummed, its strings start a few milliseconds apart, and a downstroke reaches
the thick (low) strings first and the thin (high) ones last.

For each chord of three or more notes, the short-time spectrum around the
attack is examined.  Every frequency bin gets an onset time (the flux-weighted
mean time of its energy increase).  A chord is marked when

* those times climb with pitch (a positive, correlated slope against
  log-frequency), and
* the same holds band by band: the low, middle and high thirds of the spectrum
  start in that order (monotonic, with 1.5 ms of slack for measurement noise).

The thresholds are fairly strict (slope >= 7.5 ms/octave, r >= 0.58, bands at
least 5 ms apart): only a clearly cascaded chord that runs low to high is marked.  Upstrokes cannot be told from downstrokes
this way (on rendered nylon-guitar chords an upstroke reads as a weaker
low-to-high cascade too, because the strings' attacks differ in speed), so a
cascaded chord is called a downstroke, which is by far the common case.  Block
chords were not marked on those renders.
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
MIN_SLOPE = 0.0075    # seconds per octave of pitch
MIN_CORRELATION = 0.58
BANDS = 3
BAND_SLACK = 0.0015   # seconds a band may start "early" and still count as monotonic
MIN_BAND_SPAN = 0.005
MIN_BINS = 6


def cascade(
    audio: np.ndarray, sr: int, when: float
) -> tuple[float, float, list[float]] | None:
    """``(correlation, slope s/octave, per-band onset times)`` low to high."""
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
    # Onset time of the low / middle / high third of the energy.
    order = np.argsort(x)
    cumulative = np.cumsum(w[order]) / w.sum()
    edges = [int(np.searchsorted(cumulative, k / BANDS)) for k in range(1, BANDS)]
    groups = [g for g in np.split(order, edges) if len(g)]
    band_times = [float(np.average(t[g], weights=w[g])) for g in groups]
    return float(cov / np.sqrt(vx * vt)), float(cov / vx), band_times


# (min slope s/octave, min correlation, min band span s).  "normal" is the
# default; "low" marks only unmistakable strums, "high" also slight ones.
PRESETS: dict[str, tuple[float, float, float]] = {
    "low": (0.0085, 0.62, 0.007),
    "normal": (MIN_SLOPE, MIN_CORRELATION, MIN_BAND_SPAN),
    "high": (0.0065, 0.52, 0.003),
}
DEFAULT_PRESET = "normal"


def is_downstroke(
    audio: np.ndarray,
    sr: int,
    when: float,
    notes: int,
    preset: str = DEFAULT_PRESET,
) -> dict | None:
    if notes < MIN_NOTES:
        return None
    min_slope, min_correlation, min_span = PRESETS.get(preset, PRESETS[DEFAULT_PRESET])
    result = cascade(audio, sr, when)
    if result is None:
        return None
    correlation, slope, band_times = result
    if len(band_times) < 2:
        return None
    steps = np.diff(band_times)
    monotonic = bool((steps >= -BAND_SLACK).all())
    span = band_times[-1] - band_times[0]
    if (
        slope >= min_slope
        and correlation >= min_correlation
        and monotonic
        and span >= min_span
    ):
        return {
            "direction": "down",
            "correlation": round(correlation, 3),
            "slope_ms_per_octave": round(slope * 1000.0, 2),
            "band_span_ms": round(span * 1000.0, 1),
        }
    return None


def detect_strums(
    audio_path: str,
    chords: list[tuple[float, int]],
    sr: int = 22050,
    preset: str = DEFAULT_PRESET,
) -> dict[int, dict]:
    """``{index into chords: info}`` for chords that are clear downstrokes.

    ``chords`` is a list of ``(attack time in the recording, note count)``.
    """
    import librosa

    audio, _ = librosa.load(audio_path, sr=sr, mono=True)
    out: dict[int, dict] = {}
    for index, (when, count) in enumerate(chords):
        info = is_downstroke(audio, sr, when, count, preset)
        if info:
            out[index] = info
    return out
