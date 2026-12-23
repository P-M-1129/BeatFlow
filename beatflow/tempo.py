"""Tempo estimation from the onset envelope, with octave normalization."""

from __future__ import annotations

import numpy as np

MIN_BPM = 40.0
MAX_BPM = 240.0


def normalize_bpm(bpm: float, min_bpm: float = MIN_BPM, max_bpm: float = MAX_BPM) -> float:
    """Fold a tempo into [min_bpm, max_bpm] by doubling/halving (octave choice)."""
    if bpm <= 0:
        raise ValueError("bpm must be positive")
    while bpm < min_bpm:
        bpm *= 2.0
    while bpm > max_bpm:
        bpm /= 2.0
    return float(bpm)


def comb_support(env: np.ndarray, fps: float, bpm: float) -> float:
    """Periodicity support of the envelope at a tempo (1x..4x the period)."""
    lag = fps * 60.0 / bpm
    support = 0.0
    for mult, w in ((1, 1.0), (2, 0.5), (3, 0.33), (4, 0.25)):
        l = int(round(lag * mult))
        if 0 < l < len(env) - 1:
            a, b = env[:-l], env[l:]
            support += w * float(np.dot(a, b)) / (
                np.linalg.norm(a) * np.linalg.norm(b) + 1e-12
            )
    return support


def choose_tempo(
    env: np.ndarray,
    fps: float,
    min_bpm: float = MIN_BPM,
    max_bpm: float = MAX_BPM,
    prior: float = 0.3,
    reference_bpm: float = 120.0,
    step: float = 0.02,
) -> tuple[float, float]:
    """Search a tempo grid for the best comb support, with a log-tempo prior.

    Because rhythmic patterns are periodic at the *bar* as well as the beat,
    periodicity alone cannot resolve octaves; the prior encodes that people
    tap in roughly the 80-160 BPM range. Returns (bpm, score).
    """
    n = int(np.ceil(np.log2(max_bpm / min_bpm) / step)) + 1
    grid = min_bpm * np.exp2(np.arange(n) * step)
    best_bpm, best = float(reference_bpm), -np.inf
    for bpm in grid:
        if not (min_bpm <= bpm <= max_bpm):
            continue
        s = comb_support(env, fps, bpm) - prior * abs(np.log2(bpm / reference_bpm))
        if s > best:
            best, best_bpm = s, float(bpm)
    return best_bpm, float(best)


def estimate_tempo(
    env: np.ndarray,
    fps: float,
    min_bpm: float = MIN_BPM,
    max_bpm: float = MAX_BPM,
) -> tuple[float, float]:
    """Estimate tempo (BPM) from an onset envelope by autocorrelation.

    Returns (bpm, confidence) where confidence is the normalized
    autocorrelation peak height in [0, 1].

    Harmonics of the autocorrelation are summed so the chosen tempo is the
    one whose *multiples* also show periodicity, which resolves the common
    half/double-tempo ambiguity better than the raw peak alone.
    """
    env = np.asarray(env, dtype=np.float64)
    env = env - env.mean()
    if not np.any(env):
        return float(min_bpm), 0.0
    n = len(env)
    size = 1 << int(np.ceil(np.log2(2 * n)))
    spec = np.fft.rfft(env, size)
    ac = np.fft.irfft(spec * np.conj(spec), size)[:n]
    if ac[0] > 0:
        ac = ac / ac[0]

    lag_min = max(1, int(round(fps * 60.0 / max_bpm)))
    lag_max = min(n - 1, int(round(fps * 60.0 / min_bpm)))
    if lag_max <= lag_min:
        return float(min_bpm), 0.0

    score = np.zeros(lag_max + 1)
    harmonic_w = {1: 1.0, 2: 0.5, 3: 0.33, 4: 0.25}
    for lag in range(lag_min, lag_max + 1):
        s = 0.0
        for mult, w in harmonic_w.items():
            if lag * mult < n:
                s += w * ac[lag * mult]
        score[lag] = s

    best_lag = int(np.argmax(score[lag_min : lag_max + 1])) + lag_min
    # parabolic interpolation around the peak for sub-lag precision
    if 0 < best_lag < n - 1:
        a, b, c = score[best_lag - 1], score[best_lag], score[best_lag + 1]
        denom = a - 2 * b + c
        shift = 0.5 * (a - c) / denom if abs(denom) > 1e-12 else 0.0
    else:
        shift = 0.0
    bpm = 60.0 * fps / (best_lag + shift)
    bpm = normalize_bpm(bpm, min_bpm, max_bpm)
    peak = float(score[best_lag])
    conf = float(np.clip(peak / (1.0 + 0.5 * 2), 0.0, 1.0))
    return float(bpm), conf
