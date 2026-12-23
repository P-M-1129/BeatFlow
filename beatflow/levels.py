"""Rhythm levels: the same rhythmic structure interpreted at different levels.

A beat sequence does not determine a single tempo. If a track is periodic at
70 BPM it is also periodic at 140 and 280 BPM: each level is the same musical
structure seen at a different granularity. Which one is "the beat" is not a
property of the signal alone; it is a choice of *level*.

This module makes that choice explicit:

- :func:`rhythm_levels` enumerates the levels (x1/4, x1/2, x1, x2, x4) inside
  the musically meaningful BPM range,
- :func:`level_evidence` measures, for a level, how well the onset envelope
  supports it (salience of the beats, energy between them, alternation, empty
  beats, regularity),
- :func:`recommend_level` scores the levels with a tapping-range prior and
  returns a recommendation *plus* the evidence for every level, so a listener
  can override it.

Once a level is chosen, :func:`track_at_level` re-derives the beat sequence and
:func:`beatflow.mapping` re-derives the target grid from it, so the mapping
stays consistent with the musical time structure at that level.
"""

from __future__ import annotations

import numpy as np

from .tempo import MAX_BPM, MIN_BPM, choose_tempo, normalize_bpm

# tapping range: listeners comfortably tap here, centered on 120 BPM
REF_BPM = 120.0
# prior strength pulling the level choice toward the tapping range. 1.0 was
# chosen by sweeping it on the EDM drum set and cross-checking on Candombe;
# the optimum is broad (0.8-1.5 behave similarly), so it is not a knife edge.
PRIOR = 1.0
# relative onset energy between beats that counts as "there is a level above"
FILL_REF = 0.15
# alternation below this is normal (backbeat); above it the level is likely too slow
ALT_TOL = 0.6


def rhythm_levels(
    bpm: float,
    min_bpm: float = MIN_BPM,
    max_bpm: float = MAX_BPM,
    span: int = 2,
) -> list[float]:
    """Levels ``bpm * 2**k`` for ``k in [-span, span]`` that lie in range.

    Returned ascending, so consecutive entries are one subdivision apart.
    """
    out = []
    for k in range(-span, span + 1):
        b = bpm * 2.0**k
        if min_bpm - 1e-9 <= b <= max_bpm + 1e-9:
            out.append(float(b))
    return out


def level_evidence(
    env: np.ndarray,
    fps: float,
    bpm: float,
    tightness: float = 100.0,
) -> dict:
    """Measure how well the envelope supports ``bpm`` as a beat level.

    Returns a dict with:

    - ``n_beats``: beats in the DP path at this level,
    - ``salience``: mean onset strength at the beats (vs the envelope mean),
    - ``fill``: mean onset strength halfway between beats, relative to the
      beats. High values mean a finer level is supported (there is music
      between every pair of beats).
    - ``alternation``: min/max of the mean strength on even vs odd beats. High
      values mean every other beat is weak, i.e. the level may be too slow.
    - ``dead``: fraction of beats with almost no onset support (level too fast),
    - ``regularity``: 1 - coefficient of variation of the inter-beat intervals.
    """
    from .tracker import _dp_beats

    env = np.asarray(env, dtype=np.float64)
    frames = _dp_beats(env, fps * 60.0 / bpm, tightness=tightness)
    if len(frames) < 4:
        return {
            "n_beats": int(len(frames)),
            "salience": 0.0,
            "fill": 0.0,
            "alternation": 0.0,
            "dead": 1.0,
            "regularity": 0.0,
        }
    s = env[frames]
    mean_s = float(s.mean())
    mid = env[((frames[:-1] + frames[1:]) // 2)]
    even, odd = s[0::2], s[1::2]
    k = min(len(even), len(odd))
    med = float(np.median(s)) + 1e-9
    ibi = np.diff(frames).astype(np.float64)
    return {
        "n_beats": int(len(frames)),
        "salience": mean_s / (float(env.mean()) + 1e-9),
        "fill": float(mid.mean()) / (mean_s + 1e-9),
        "alternation": (
            float(min(even[:k].mean(), odd[:k].mean()) / (max(even[:k].mean(), odd[:k].mean()) + 1e-9))
            if k
            else 0.0
        ),
        "dead": float(np.mean(s < 0.5 * med)),
        "regularity": float(max(0.0, 1.0 - np.std(ibi) / (np.mean(ibi) + 1e-9))),
    }


def level_score(ev: dict, bpm: float, ref_bpm: float = REF_BPM, prior: float = PRIOR) -> float:
    """Scalar plausibility of a level (higher is better).

    ``fill bonus - alternation penalty - dead penalty
    - prior * |log2(bpm / ref)|``

    Deliberately *not* a function of raw salience. Mean onset strength at the
    beats always favors the slower level (half as many beats, each at least as
    strong), so a ``log(salience)`` term is a systematic bias toward half
    tempo: measured on EDM it gives 2.32 for the half-tempo level vs 2.06 for
    the true one. Removing it raises tempo-octave accuracy from 0.17 to 0.40
    on EDM and from 0.17 to 0.92 on Candombe.

    The remaining terms: ``fill`` (energy between beats) favors faster levels,
    ``alternation`` punishes levels where every beat is equally strong (a sign
    of sitting at half tempo), ``dead`` punishes levels with empty beats (too
    fast), and the prior anchors the tapping range.
    """
    fill = min(ev["fill"] / FILL_REF, 1.0)
    # alternation is min/max of the even/odd beat strengths. In backbeat music
    # the true level alternates (snare on 2 and 4), so low is normal; a HIGH
    # value means every beat is equally strong, i.e. the level is probably one
    # octave too slow and we are sitting on every other beat.
    alt = max(0.0, ev["alternation"] - ALT_TOL)
    return float(
        1.0 * fill
        - 1.0 * alt
        - 2.0 * ev["dead"]
        - prior * abs(np.log2(bpm / ref_bpm))
    )


def recommend_level(
    env: np.ndarray,
    fps: float,
    bpm: float | None = None,
    prior: float = PRIOR,
    ref_bpm: float = REF_BPM,
    min_bpm: float = MIN_BPM,
    max_bpm: float = MAX_BPM,
    span: int = 2,
    tightness: float = 100.0,
) -> dict:
    """Recommend a rhythm level and the evidence.

    if ``bpm`` is None the base tempo is chosen first with
    :func:`beatflow.tempo.choose_tempo`. Returns ``{"bpm", "score", "levels"}``
    where ``levels`` is a list of ``{"bpm", "score", "evidence"}`` ascending.
    """
    if bpm is None:
        bpm, _ = choose_tempo(env, fps, min_bpm=min_bpm, max_bpm=max_bpm, prior=prior)
    bpm = normalize_bpm(bpm, min_bpm, max_bpm)
    levels = []
    for b in rhythm_levels(bpm, min_bpm, max_bpm, span=span):
        ev = level_evidence(env, fps, b, tightness=tightness)
        levels.append({"bpm": b, "score": level_score(ev, b, ref_bpm, prior), "evidence": ev})
    best = max(levels, key=lambda r: r["score"])
    return {"bpm": best["bpm"], "score": best["score"], "base_bpm": bpm, "levels": levels}


def track_at_level(
    env: np.ndarray,
    fps: float,
    bpm: float,
    tightness: float = 100.0,
    do_refine: bool = True,
) -> dict:
    """Interpret beats with the tempo fixed to a chosen level.

    Manual level selection is just this: the listener picks ``bpm`` and the
    beat sequence (and therefore the mapping grid) is re-derived at it.
    """
    from .interpret import analyze_beats

    return analyze_beats(env, fps, bpm=bpm, tightness=tightness, do_refine=do_refine)


def analyze_two_band(
    y: np.ndarray,
    sr: int,
    band_center_hz: float = 60.0,
    band_width_oct: float = 2.0,
    tightness: float = 100.0,
) -> dict:
    """Full-band level choice, low-band phase, in one call.

    The two bands see different things, which is why this works better than
    either alone on real drum recordings (Candombe: F 0.813 vs 0.781 low-only
    and 0.571 full-only, tempo-octave accuracy 0.97):

    - the full band hears every drum, so it judges *which level* the pattern
      is at,
    - the low band is dominated by the bass drum that marks the tactus, so it
      places beats on the pulse rather than on the brighter figures.

    Returns the interpreted beats plus both tempo estimates.
    """
    from .interpret import analyze_beats
    from .onset import onset_envelope

    full, ff = onset_envelope(y, sr)
    low, fl = onset_envelope(y, sr, band_center_hz=band_center_hz, band_width_oct=band_width_oct)

    full_res = analyze_beats(full, ff, tightness=tightness)
    low_res = analyze_beats(low, fl, tightness=tightness)
    res = track_at_level(low, fl, full_res["bpm"], tightness=tightness)
    return {
        **res,
        "level_bpm": float(full_res["bpm"]),
        "low_band_bpm": float(low_res["bpm"]),
        "band_center_hz": band_center_hz,
    }
