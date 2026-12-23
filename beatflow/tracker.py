"""Beat tracking: dynamic programming over the onset envelope (Ellis-style)."""

from __future__ import annotations

import numpy as np

from .tempo import MAX_BPM, MIN_BPM, choose_tempo


def _dp_beats(env: np.ndarray, period: float, tightness: float = 100.0) -> np.ndarray:
    """Find the best beat path for a fixed period (in frames).

    Maximizes sum of onset strength at beats minus a penalty on deviation of
    each inter-beat interval from ``period``. Returns frame indices.
    """
    n = len(env)
    if n == 0 or period <= 0:
        return np.array([], dtype=int)
    period = float(period)
    lo = max(1, int(np.floor(period / 2)))
    hi = max(lo + 1, int(np.ceil(period * 2)))

    # score[i] = best cumulative score of a path ending at frame i
    score = env.astype(np.float64).copy()
    back = np.full(n, -1, dtype=np.int64)
    for i in range(lo, n):
        # candidate predecessors j in [i - hi, i - lo]
        js = np.arange(max(0, i - hi), max(0, i - lo) + 1)
        if len(js) == 0:
            continue
        penalty = -tightness * np.log((i - js) / period) ** 2
        cand = score[js] + penalty
        k = int(np.argmax(cand))
        if cand[k] > score[i]:
            score[i] = env[i] + cand[k]
            back[i] = js[k]

    # best end point
    end = int(np.argmax(score))
    beats = [end]
    while back[beats[-1]] >= 0:
        beats.append(int(back[beats[-1]]))
    return np.array(beats[::-1], dtype=int)


def track_beats(
    env: np.ndarray,
    fps: float,
    bpm: float | None = None,
    tightness: float = 100.0,
    tempo_prior: float = 0.3,
) -> tuple[np.ndarray, float]:
    """Track beats on an onset envelope.

    Returns (beat times in seconds, tempo bpm). If ``bpm`` is None the tempo is
    chosen by :func:`beatflow.tempo.choose_tempo` (comb support + tapping-range
    prior), which handles half/double-tempo ambiguities.
    """
    if bpm is None:
        bpm, _ = choose_tempo(env, fps, prior=tempo_prior)
    period = fps * 60.0 / bpm
    frames = _dp_beats(env, period, tightness=tightness)
    return frames / fps, float(bpm)
