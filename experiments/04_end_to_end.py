"""Experiment 4: end-to-end acceptance test.

Runs the full pipeline (interpret -> map -> transform) on every test track for
several target BPMs and checks the SPEC acceptance criteria:

- beat alignment against reference annotations (F-measure, median abs error),
- mapping validity (ordering, constant spacing, monotonic correspondence),
- rendered duration vs the mapped timeline,
- pitch preservation on a sustained tone,
- no clipping introduced by the transformation,
- beat grid of the *rendered* audio re-tracked and compared to the target grid.

Usage: python experiments/04_end_to_end.py
Writes experiments/results/04_end_to_end.json and rendered WAVs to
experiments/output/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beatflow import (  # noqa: E402
    analyze_beats,
    beat_metrics,
    load_audio,
    onset_envelope,
    render_fixed_bpm,
    save_audio,
    track_beats,
    validate_mapping,
)
from beatflow.evaluate import load_annotations  # noqa: E402

DATA = ROOT / "data" / "testset"
OUT = ROOT / "experiments" / "output"
RESULTS = ROOT / "experiments" / "results"
TARGETS = [100.0, 150.0]
PITCH_TOL = 0.01  # 1 % pitch drift (SPEC)
DUR_TOL = 0.02  # 2 % duration (SPEC)


def estimate_f0(x: np.ndarray, sr: int, lo_hz: float = 60.0, hi_hz: float = 2000.0) -> float:
    """Fundamental frequency by autocorrelation (for the pitch check)."""
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    if not np.any(x):
        return 0.0
    ac = np.correlate(x, x, mode="full")[len(x) - 1 :]
    lo, hi = int(sr / hi_hz), min(len(ac) - 1, int(sr / lo_hz))
    if hi <= lo:
        return 0.0
    lag = lo + int(np.argmax(ac[lo:hi]))
    return sr / lag if lag else 0.0


def pitch_check(sr: int, target_bpm: float) -> dict:
    """Stretch a sustained tone by the factor the pipeline would use."""
    from beatflow.transform import wsola

    f = 220.0
    t = np.arange(int(sr * 4)) / sr
    tone = (0.4 * np.sin(2 * np.pi * f * t)).astype(np.float32)
    rate = 120.0 / target_bpm
    out = wsola(tone, rate)
    mid = out[len(out) // 4 : len(out) // 4 + int(sr * 2)]
    f0 = estimate_f0(mid, sr)
    drift = abs(f0 - f) / f
    return {"rate": rate, "f0_in": f, "f0_out": f0, "drift": drift, "ok": drift <= PITCH_TOL}


def run_track(name: str, audio: Path, ann: Path, target_bpm: float) -> dict:
    y, sr = load_audio(str(audio), sr=22050)
    env, fps = onset_envelope(y, sr)
    interp = analyze_beats(env, fps)
    beats = interp["beats"]
    ref = load_annotations(ann)

    val = validate_mapping(beats, target_bpm)
    res = render_fixed_bpm(y, sr, beats, target_bpm)
    out = res["audio"]

    # duration: lead-in + n_beats * period is what the mapping prescribes;
    # the tail after the last beat continues at the last interval's rate.
    lead = beats[0]
    mapped = lead + (len(beats) - 1) * 60.0 / target_bpm
    tail_in = max(0.0, len(y) / sr - beats[-1])
    tail_out = tail_in * (60.0 / target_bpm) / max(beats[-1] - beats[-2], 1e-3)
    expected = mapped + tail_out
    dur_err = abs(res["duration"] - expected) / expected

    # clipping: samples the transformation pushed to full scale that were not
    # already there in the source
    src_clipped = int(np.sum(np.abs(y) >= 0.999))
    out_clipped = int(np.sum(np.abs(out) >= 0.999))

    # re-track the rendered audio and compare with the target grid
    env2, fps2 = onset_envelope(out, sr)
    est2, bpm2 = track_beats(env2, fps2, bpm=target_bpm)
    grid = (
        np.arange(est2[0], est2[-1] + 1e-9, 60.0 / target_bpm) if len(est2) > 1 else np.array([])
    )
    grid_metrics = beat_metrics(est2, grid) if len(grid) else {"f_measure": 0.0}

    save_audio(str(OUT / f"{name}_to_{int(target_bpm)}.wav"), out, sr)
    return {
        "source_bpm": interp["bpm"],
        "n_beats": int(len(beats)),
        "beat_metrics": beat_metrics(beats, ref),
        "mapping_ok": val["ok"],
        "mapping_issues": val["issues"],
        "duration": res["duration"],
        "duration_expected": expected,
        "duration_rel_err": dur_err,
        "duration_ok": dur_err <= DUR_TOL,
        "clipped_src": src_clipped,
        "clipped_out": out_clipped,
        "clip_ok": out_clipped <= src_clipped,
        "retracked_bpm": bpm2,
        "grid_f_measure": grid_metrics["f_measure"],
    }


def main() -> None:
    manifest = json.loads((DATA / "manifest.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    rows = {}
    for bpm in TARGETS:
        per_track = {}
        for tr in manifest["tracks"]:
            m = run_track(
                tr["name"], DATA / tr["audio"], DATA / tr["annotation"], bpm
            )
            per_track[tr["name"]] = m
        fm = np.mean([m["beat_metrics"]["f_measure"] for m in per_track.values()])
        mae = np.mean([m["beat_metrics"]["mae"] for m in per_track.values()])
        rows[str(bpm)] = {
            "per_track": per_track,
            "aggregate": {
                "f_measure": float(fm),
                "mae": float(mae),
                "mapping_ok": all(m["mapping_ok"] for m in per_track.values()),
                "duration_ok": all(m["duration_ok"] for m in per_track.values()),
                "clip_ok": all(m["clip_ok"] for m in per_track.values()),
                "grid_f_measure": float(
                    np.mean([m["grid_f_measure"] for m in per_track.values()])
                ),
                "max_duration_rel_err": float(
                    max(m["duration_rel_err"] for m in per_track.values())
                ),
            },
        }
        print(f"\n== target {bpm:.0f} BPM ==")
        print(f"{'track':12s} {'F':>6s} {'MAE(ms)':>8s} {'map':>4s} {'dur err':>8s} {'clip':>5s} {'gridF':>6s}")
        for name, m in per_track.items():
            print(
                f"{name:12s} {m['beat_metrics']['f_measure']:6.3f} "
                f"{1000 * m['beat_metrics']['mae']:8.1f} {str(m['mapping_ok']):>4s} "
                f"{100 * m['duration_rel_err']:7.2f}% {m['clipped_out']:5d} "
                f"{m['grid_f_measure']:6.3f}"
            )
        a = rows[str(bpm)]["aggregate"]
        print(
            f"{'MEAN':12s} {a['f_measure']:6.3f} {1000 * a['mae']:8.1f} "
            f"{str(a['mapping_ok']):>4s} {100 * a['max_duration_rel_err']:7.2f}% "
            f"{'':5s} {a['grid_f_measure']:6.3f}"
        )

    pitch = {str(b): pitch_check(22050, b) for b in TARGETS}
    print("\n== pitch preservation (sustained 220 Hz tone) ==")
    for b, p in pitch.items():
        print(f"target {b:>5s} BPM  rate {p['rate']:.3f}  f0 {p['f0_out']:.2f} Hz  drift {100 * p['drift']:.2f}%  ok={p['ok']}")

    payload = {"targets": rows, "pitch": pitch}
    (RESULTS / "04_end_to_end.json").write_text(json.dumps(payload, indent=1, default=float))

    ok = (
        all(r["aggregate"]["mapping_ok"] for r in rows.values())
        and all(r["aggregate"]["duration_ok"] for r in rows.values())
        and all(r["aggregate"]["clip_ok"] for r in rows.values())
        and all(p["ok"] for p in pitch.values())
        and all(r["aggregate"]["f_measure"] >= 0.8 for r in rows.values())
        and all(r["aggregate"]["mae"] <= 0.070 for r in rows.values())
    )
    print(f"\nACCEPTANCE: {'PASS' if ok else 'FAIL'}")
    print(f"wrote {RESULTS / '04_end_to_end.json'}")


if __name__ == "__main__":
    main()
