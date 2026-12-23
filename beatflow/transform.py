"""Audio transformation: retime to the fixed-BPM timeline, keep pitch.

The retiming is a *time warp* driven by the mapping: original beat ``k`` must
land on target time ``t_k = beats[0] + k * 60/target_bpm``. Between two beats
the warp is linear, so each beat interval is played at a constant rate
``(t_{k+1} - t_k) / (b_{k+1} - b_k)``; the lead-in before the first beat and
the tail after the last beat keep their local rate.

Synthesis is WSOLA (waveform-similarity overlap-add): frames are read from the
input at warp-determined analysis positions and overlap-added at a constant
output hop, each frame's exact offset being chosen so that it best aligns with
the previous frame's tail. Duration changes, the local waveform period does
not, so pitch is preserved.

Unlike per-segment stretching, the warp is continuous across beats, so there
are no seams at beat boundaries.
"""

from __future__ import annotations

import numpy as np

from .mapping import map_to_fixed_bpm
from .tempo import normalize_bpm


def _warp_knots(beats: np.ndarray, target_bpm: float) -> tuple[np.ndarray, np.ndarray]:
    """Knots (input time, output time) of the piecewise-linear time warp.

    The lead-in is preserved (first beat keeps its original time), every beat
    is placed on the fixed grid, and the tail continues at the rate of the last
    beat interval.
    """
    beats = np.asarray(beats, dtype=np.float64)
    target = map_to_fixed_bpm(beats, target_bpm)
    src = np.concatenate([[0.0], beats])
    dst = np.concatenate([[0.0], target])
    return src, dst


def warp_times(t: np.ndarray | float, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Forward warp: input time -> output time (linear extrapolation outside)."""
    return np.interp(t, src, dst)


def unwarp_times(t: np.ndarray | float, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Inverse warp: output time -> input time (linear extrapolation outside)."""
    return np.interp(t, dst, src)


def _best_offset(
    y: np.ndarray, center: int, ref: np.ndarray, search: int, frame_len: int
) -> int:
    """Offset in [center-search, center+search] best matching ``ref``.

    ``ref`` is the tail of the previous frame, i.e. the waveform that would
    naturally overlap-add next. Maximizing normalized cross-correlation keeps
    the phase continuous.
    """
    lo = max(0, center - search)
    hi = min(len(y) - frame_len, center + search)
    if hi <= lo:
        return max(0, min(center, len(y) - frame_len))
    segs = np.lib.stride_tricks.sliding_window_view(y[lo : hi + frame_len], frame_len)
    ref_e = ref - ref.mean()
    segs_e = segs - segs.mean(axis=1, keepdims=True)
    num = segs_e @ ref_e
    den = np.linalg.norm(segs_e, axis=1) * np.linalg.norm(ref_e) + 1e-12
    return lo + int(np.argmax(num / den))


def wsola(
    y: np.ndarray,
    rate: float,
    frame_len: int = 1024,
    hop: int | None = None,
    search: int = 256,
    win: np.ndarray | None = None,
) -> np.ndarray:
    """Time-stretch ``y`` by ``rate`` (output/input duration; 1.0 = unchanged).

    rate > 1 lengthens the signal, rate < 1 shortens it. Pitch is preserved.
    """
    y = np.asarray(y, dtype=np.float32)
    if abs(rate - 1.0) < 1e-6 or len(y) < frame_len * 2:
        return y.copy()
    t = np.arange(len(y), dtype=np.float64)
    return wsola_warp(y, t, t * rate, frame_len=frame_len, hop=hop, search=search, win=win)


def wsola_warp(
    y: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    frame_len: int = 1024,
    hop: int | None = None,
    search: int = 256,
    win: np.ndarray | None = None,
) -> np.ndarray:
    """WSOLA synthesis along a time warp given by knots (``src`` -> ``dst``).

    ``src`` and ``dst`` are in samples. The output length is ``dst`` evaluated
    at the end of the signal.
    """
    y = np.asarray(y, dtype=np.float32)
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    n = len(y)
    if n < frame_len * 2 or len(src) < 2:
        return y.copy()
    if hop is None:
        hop = frame_len // 2
    if win is None:
        # periodic Hann: sums to exactly 1 at 50 % overlap
        win = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(frame_len) / frame_len)).astype(
            np.float64
        )

    # clamp knots to the signal, keeping them strictly increasing
    keep = (src >= 0) & (src <= n)
    src, dst = src[keep], dst[keep]
    if len(src) < 2:
        return y.copy()
    out_len = int(round(np.interp(n, src, dst)))

    out = np.zeros(out_len + frame_len, dtype=np.float64)
    weight = np.zeros(out_len + frame_len, dtype=np.float64)

    pos_out = 0
    prev_tail = None
    while pos_out + frame_len <= out_len + hop:
        center = int(round(np.interp(pos_out, dst, src)))
        center = min(center, n - frame_len)
        center = max(center, 0)
        if prev_tail is None:
            off = center
        else:
            off = _best_offset(y, center, prev_tail, search, frame_len)
        seg = y[off : off + frame_len].astype(np.float64)
        out[pos_out : pos_out + frame_len] += seg * win
        weight[pos_out : pos_out + frame_len] += win
        prev_tail = y[off + hop : off + hop + frame_len]
        if len(prev_tail) < frame_len:  # pad the reference at the end
            prev_tail = np.pad(prev_tail, (0, frame_len - len(prev_tail)))
        pos_out += hop

    out, weight = out[:out_len], weight[:out_len]
    # interior: divide by the overlap-add weight (constant 1 for Hann at 50 %)
    valid = weight > 0.5
    out[valid] /= weight[valid]
    # edges: the window weight is < 1 (first/last half frame), so read the
    # input directly at the warped position instead of amplifying by 1/w
    edge = ~valid
    if np.any(edge):
        idx = np.flatnonzero(edge)
        pos_in = np.interp(idx, dst, src)
        out[idx] = np.interp(pos_in, np.arange(n), y)
    return out.astype(np.float32)


def stretch_to_fixed_bpm(
    y: np.ndarray,
    sr: int,
    beats: np.ndarray,
    target_bpm: float,
    frame_len: int = 1024,
    search: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Retime ``y`` so every beat interval becomes exactly one target period.

    Returns (rendered audio, target beat times).
    """
    beats = np.asarray(beats, dtype=np.float64)
    if len(beats) < 2:
        return y.copy(), beats
    period = 60.0 / normalize_bpm(target_bpm)
    src_t, dst_t = _warp_knots(beats, target_bpm)
    # tail continues at the rate of the last beat interval
    last_period = max(beats[-1] - beats[-2], 1e-3)
    dur = len(y) / sr
    if dur > beats[-1]:
        src_t = np.append(src_t, dur)
        dst_t = np.append(dst_t, dst_t[-1] + (dur - beats[-1]) * period / last_period)
    audio = wsola_warp(
        y, src_t * sr, dst_t * sr, frame_len=frame_len, search=search
    )
    # dst_t[0] is the origin (t=0), not a beat: beat k is at dst_t[k + 1]
    tgt = dst_t[1 : len(beats) + 1]
    return audio, tgt


def render_fixed_bpm(
    y: np.ndarray,
    sr: int,
    beats: np.ndarray,
    target_bpm: float,
    frame_len: int = 1024,
    search: int = 256,
) -> dict:
    """Convenience wrapper returning audio plus mapping metadata."""
    audio, tgt = stretch_to_fixed_bpm(
        y, sr, beats, target_bpm, frame_len=frame_len, search=search
    )
    return {
        "audio": audio,
        "sr": sr,
        "target_beats": tgt,
        "target_bpm": normalize_bpm(target_bpm),
        "duration": len(audio) / sr,
    }
