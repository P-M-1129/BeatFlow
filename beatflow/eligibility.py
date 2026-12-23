"""Eligibility: which music can BeatFlow analyze, and how well?

The pipeline assumes a *trackable pulse*: a beat sequence a listener could tap
along to. Music without a single pulse, or whose pulse changes continuously,
is out of scope (SPEC non-goals). This module makes that boundary explicit
instead of leaving it implicit in the tracker.

- :func:`pulse_diagnostics` measures, from the onset envelope alone, how
  pulse-like the music is: periodicity strength, tempo stability over time,
  and how much of the track is covered by a consistent beat.
- :func:`classify` turns those numbers into ``eligible`` / ``conditional`` /
  ``excluded`` together with the reasons.

Nothing here needs reference annotations, so it also works on real music.
"""

from __future__ import annotations

import numpy as np

from .tempo import MAX_BPM, MIN_BPM, choose_tempo, comb_support

# thresholds on the diagnostics (see below); deliberately conservative
EXCLUDE_SUPPORT = 0.15  # no periodic structure at all
EXCLUDE_STABILITY = 0.08  # tempo wanders more than this (relative std)
COND_SUPPORT = 0.35
COND_STABILITY = 0.03
COND_COVERAGE = 0.6


def _windowed_tempo(
    env: np.ndarray, fps: float, win_s: float = 8.0, hop_s: float = 4.0
) -> list[float]:
    """Tempo estimate in successive windows, to see whether it is stable.

    Windows with almost no onset energy (silence, a breakdown) carry no tempo
    evidence, so they are skipped instead of contributing a random estimate.
    """
    n = len(env)
    win, hop = int(win_s * fps), int(hop_s * fps)
    if n < win:
        return []
    starts = list(range(0, n - win + 1, hop))
    energies = np.array([np.mean(env[s : s + win] ** 2) for s in starts])
    floor = 0.05 * float(np.median(energies))
    return [
        choose_tempo(env[s : s + win], fps)[0]
        for s, e in zip(starts, energies)
        if e > floor
    ]


def pulse_diagnostics(
    env: np.ndarray, fps: float, min_bpm: float = MIN_BPM, max_bpm: float = MAX_BPM
) -> dict:
    """Measure how pulse-like the music is.

    - ``support``: comb support of the best tempo (periodicity strength),
    - ``bpm``: best tempo,
    - ``stability``: relative std of the tempo estimated in 8 s windows
      (0 = perfectly steady),
    - ``window_tempos``: those per-window tempos,
    - ``coverage``: fraction of the track whose local tempo is within 5 % of
      the global one,
    - ``duration``: track length in seconds.
    """
    env = np.asarray(env, dtype=np.float64)
    bpm, _ = choose_tempo(env, fps, min_bpm=min_bpm, max_bpm=max_bpm)
    support = comb_support(env, fps, bpm)
    tempos = _windowed_tempo(env, fps)
    if tempos:
        arr = np.array(tempos)
        med = float(np.median(arr)) + 1e-9
        # robust dispersion: one window spanning a silence or a breakdown must
        # not decide the verdict, so use the scaled median absolute deviation
        stability = float(1.4826 * np.median(np.abs(arr - med)) / med)
        coverage = float(np.mean(np.abs(np.log2(arr / bpm)) < 0.07))
    else:
        stability, coverage = 0.0, 1.0
    return {
        "bpm": float(bpm),
        "support": float(support),
        "stability": stability,
        "coverage": coverage,
        "window_tempos": tempos,
        "duration": float(len(env) / fps),
    }


def classify(diag: dict) -> dict:
    """Map diagnostics to ``eligible`` / ``conditional`` / ``excluded``.

    - *excluded*: no periodic structure, or the tempo wanders so much that a
      single fixed beat grid is meaningless (free jazz, ambient, rubato
      classical, gradual accelerando).
    - *conditional*: a pulse exists but is weak or drifts, so results need
      checking (swing, latin, folk, piano solo, slow ballads).
    - *eligible*: a strong, steady pulse (EDM, pop, rock, hip-hop, funk).
    """
    reasons: list[str] = []
    status = "eligible"
    if diag["support"] < EXCLUDE_SUPPORT:
        status = "excluded"
        reasons.append(f"no periodic structure (support {diag['support']:.2f})")
    elif diag["stability"] > EXCLUDE_STABILITY:
        status = "excluded"
        reasons.append(f"tempo changes continuously (stability {diag['stability']:.2f})")
    elif (
        diag["support"] < COND_SUPPORT
        or diag["stability"] > COND_STABILITY
        or diag["coverage"] < COND_COVERAGE
    ):
        status = "conditional"
        if diag["support"] < COND_SUPPORT:
            reasons.append(f"weak periodicity (support {diag['support']:.2f})")
        if diag["stability"] > COND_STABILITY:
            reasons.append(f"tempo drift (stability {diag['stability']:.2f})")
        if diag["coverage"] < COND_COVERAGE:
            reasons.append(f"inconsistent tempo (coverage {diag['coverage']:.2f})")
    if not reasons:
        reasons.append("strong, steady pulse")
    return {"status": status, "reasons": reasons}


def assess(
    env: np.ndarray, fps: float, min_bpm: float = MIN_BPM, max_bpm: float = MAX_BPM
) -> dict:
    """Diagnostics + classification in one call."""
    diag = pulse_diagnostics(env, fps, min_bpm, max_bpm)
    return {**diag, **classify(diag)}
