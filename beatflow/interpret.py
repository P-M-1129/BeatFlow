"""Beat interpretation: turn raw tracked beats into a usable, clean sequence.

Raw DP output is a *candidate* beat path. Interpretation fixes the classic
failure modes: missing beats (gaps), doubled beats (spurious detections),
half/double tempo (octave errors), and small timing offsets against onsets.
"""

from __future__ import annotations

import numpy as np

from .tempo import normalize_bpm


def _local_period(beats: np.ndarray) -> float:
    if len(beats) < 2:
        return 0.0
    return float(np.median(np.diff(beats)))


def clean_beats(beats: np.ndarray, tol: float = 0.3) -> np.ndarray:
    """Remove duplicates, enforce strict ordering, and fill gaps.

    - Beats closer than ``tol`` x local period are merged (spurious doubles).
    - Gaps of ~2 periods are filled with one interpolated beat, gaps of ~3
      with two, etc. (missing beats), up to 4 periods.
    """
    beats = np.sort(np.asarray(beats, dtype=np.float64))
    if len(beats) < 2:
        return beats
    period = _local_period(beats)
    if period <= 0:
        return beats

    # 1) merge doubles
    merged = [beats[0]]
    for b in beats[1:]:
        if b - merged[-1] < tol * period:
            merged[-1] = 0.5 * (merged[-1] + b)
        else:
            merged.append(b)
    beats = np.array(merged)

    # 2) fill gaps
    filled = [beats[0]]
    for a, b in zip(beats[:-1], beats[1:]):
        gap = b - a
        k = int(round(gap / period))
        if 2 <= k <= 4:
            for m in range(1, k):
                filled.append(a + m * gap / k)
        filled.append(b)
    return np.array(filled)


def refine_beats(
    beats: np.ndarray, env: np.ndarray, fps: float, window: float = 0.07
) -> np.ndarray:
    """Snap each beat to the strongest onset within +/- ``window`` seconds.

    This corrects the constant offset between DP frames and true attacks
    without changing the beat count or ordering.
    """
    if len(env) == 0:
        return beats
    w = max(1, int(round(window * fps)))
    out = beats.copy()
    for i, t in enumerate(beats):
        f = int(round(t * fps))
        lo, hi = max(0, f - w), min(len(env), f + w + 1)
        if hi > lo:
            j = lo + int(np.argmax(env[lo:hi]))
            # only move if the local peak is meaningfully stronger
            if env[j] > 0.5 * env[f] if f < len(env) else True:
                out[i] = j / fps
    # keep strictly increasing after refinement
    for i in range(1, len(out)):
        if out[i] <= out[i - 1]:
            out[i] = out[i - 1] + 1.0 / fps
    return out


def analyze_beats(
    env: np.ndarray,
    fps: float,
    bpm: float | None = None,
    tightness: float = 100.0,
    do_refine: bool = True,
) -> dict:
    """Full beat interpretation pipeline: track -> clean -> refine.

    Returns a dict with keys ``beats`` (times in s), ``bpm``, ``period``,
    ``confidence`` (regularity of inter-beat intervals in [0, 1]).
    """
    from .tracker import track_beats

    raw, tempo = track_beats(env, fps, bpm=bpm, tightness=tightness)
    tempo = normalize_bpm(tempo)
    cleaned = clean_beats(raw)
    beats = refine_beats(cleaned, env, fps) if do_refine else cleaned

    if len(beats) >= 3:
        ibi = np.diff(beats)
        cv = np.std(ibi) / max(np.mean(ibi), 1e-9)
        conf = float(np.clip(1.0 - cv, 0.0, 1.0))
    else:
        conf = 0.0
    return {
        "beats": beats,
        "bpm": float(tempo),
        "period": float(60.0 / tempo) if tempo else 0.0,
        "confidence": conf,
    }
