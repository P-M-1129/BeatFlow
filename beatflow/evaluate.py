"""Evaluation: beat matching and standard beat-tracking metrics.

Metrics follow the MIREX-style definitions:
- F-measure with a +/- window (default 70 ms),
- P-score (correct beats, allowing a one-beat phase offset),
- Cemgil (Gaussian error score),
- Goto (window size from tempo, continuity check).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DEFAULT_TOL = 0.070  # 70 ms


def match_beats(
    est: np.ndarray, ref: np.ndarray, tol: float = DEFAULT_TOL
) -> list[tuple[int, int]]:
    """Greedy nearest-neighbour matching within ``tol`` seconds.

    Returns a list of (ref_index, est_index) pairs, one-to-one.
    """
    est = np.asarray(est, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    if len(est) == 0 or len(ref) == 0:
        return []
    pairs = []
    used = np.zeros(len(est), dtype=bool)
    for i, r in enumerate(ref):
        d = np.abs(est - r)
        d[used] = np.inf
        j = int(np.argmin(d))
        if d[j] <= tol:
            pairs.append((i, j))
            used[j] = True
    return pairs


def beat_metrics(
    est: np.ndarray, ref: np.ndarray, tol: float = DEFAULT_TOL
) -> dict:
    """Compute F-measure, P-score, Cemgil, Goto, and timing errors."""
    est = np.asarray(est, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    pairs = match_beats(est, ref, tol)
    n_match = len(pairs)

    precision = n_match / len(est) if len(est) else 0.0
    recall = n_match / len(ref) if len(ref) else 0.0
    f = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    # P-score: allow a single global phase shift of +/- one beat
    p_score = f
    if len(est) > 1 and len(ref) > 1:
        period = float(np.median(np.diff(ref)))
        best = f
        for shift in (-period, period):
            shifted = est + shift
            m = len(match_beats(shifted, ref, tol))
            p = m / len(shifted) if len(shifted) else 0.0
            r = m / len(ref) if len(ref) else 0.0
            best = max(best, 2 * p * r / (p + r) if p + r else 0.0)
        p_score = best

    # Cemgil: sum over ref beats of exp(-err^2 / (2 sigma^2)), sigma = tol/4
    sigma = tol / 4.0
    if len(est) and len(ref):
        d = np.abs(est[:, None] - ref[None, :]).min(axis=0)
        cemgil = float(np.mean(np.exp(-(d**2) / (2 * sigma**2))))
    else:
        cemgil = 0.0

    # Goto: window = tol, plus continuity (beats not too far apart)
    goto = f
    if len(ref) > 1:
        period = float(np.median(np.diff(ref)))
        if period > 0:
            ok_cont = len(est) < 2 or np.all(np.diff(est) < 2 * period)
            if not ok_cont:
                goto = f * 0.5

    if pairs:
        err = np.array([est[j] - ref[i] for i, j in pairs])
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err**2)))
        bias = float(np.mean(err))
    else:
        mae = rmse = bias = float("nan")

    return {
        "f_measure": float(f),
        "p_score": float(p_score),
        "cemgil": cemgil,
        "goto": float(goto),
        "n_ref": int(len(ref)),
        "n_est": int(len(est)),
        "n_matched": int(n_match),
        "mae": mae,
        "rmse": rmse,
        "bias": bias,
    }


def load_annotations(path: str | Path) -> np.ndarray:
    """Load reference beat times from a JSON file (list or {"beats": [...]})."""
    data = json.loads(Path(path).read_text())
    if isinstance(data, dict):
        data = data.get("beats", data.get("beat_times", []))
    return np.asarray(data, dtype=np.float64)


def evaluate_dataset(results: list[dict], tol: float = DEFAULT_TOL) -> dict:
    """Aggregate per-track metric dicts into mean scores."""
    keys = ["f_measure", "p_score", "cemgil", "goto", "mae", "rmse"]
    agg = {}
    for k in keys:
        vals = [r[k] for r in results if k in r and np.isfinite(r[k])]
        agg[k] = float(np.mean(vals)) if vals else float("nan")
    agg["n_tracks"] = len(results)
    return agg
