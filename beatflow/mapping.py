"""Temporal mapping: original beat times -> fixed-BPM timeline."""

from __future__ import annotations

import numpy as np

from .tempo import normalize_bpm


def map_to_fixed_bpm(beats: np.ndarray, target_bpm: float) -> np.ndarray:
    """Map a beat sequence onto a fixed-BPM grid.

    Beat ``i`` keeps its ordinal position but is placed at ``i * 60/target``.
    The first beat stays at its original time so the track's lead-in is
    preserved. Returns target times in seconds.
    """
    beats = np.asarray(beats, dtype=np.float64)
    if len(beats) == 0:
        return beats
    target_bpm = normalize_bpm(target_bpm)
    period = 60.0 / target_bpm
    t0 = beats[0]
    return t0 + np.arange(len(beats)) * period


def mapping_table(beats: np.ndarray, target_bpm: float) -> np.ndarray:
    """Return an (N, 3) array of (beat_index, original_time, target_time)."""
    target = map_to_fixed_bpm(beats, target_bpm)
    idx = np.arange(len(beats), dtype=np.float64)
    return np.column_stack([idx, np.asarray(beats, dtype=np.float64), target])


def validate_mapping(beats: np.ndarray, target_bpm: float, tol: float = 1e-6) -> dict:
    """Check ordering, constant spacing and monotonic correspondence.

    Returns {"ok": bool, "issues": [...], "period": float}.
    """
    beats = np.asarray(beats, dtype=np.float64)
    target = map_to_fixed_bpm(beats, target_bpm)
    period = 60.0 / normalize_bpm(target_bpm)
    issues: list[str] = []
    if len(target) > 1:
        if not np.all(np.diff(target) > 0):
            issues.append("target beats are not strictly increasing")
        spacing = np.diff(target)
        if np.max(np.abs(spacing - period)) > tol:
            issues.append("target spacing is not constant")
        if not np.all(np.diff(beats) > 0):
            issues.append("original beats are not strictly increasing")
        # rank correspondence: order preserved by construction, verify anyway
        if not np.all(np.argsort(np.argsort(beats)) == np.arange(len(beats))):
            issues.append("beat order not preserved")
    return {"ok": not issues, "issues": issues, "period": float(period)}
