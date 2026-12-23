"""Experiment 7: real music - Uruguayan Candombe drumming.

Evaluates the pipeline on the Candombe dataset (35 performances, expert
beat/downbeat annotations, 44.1 kHz stereo FLAC). This is the first *real*
music in the project, and it is drum-only with a strong pulse, so it is
"eligible" by construction - but the pulse is carried by the big *piano* drum
while the chico/repique play much denser, brighter patterns.

What is measured:

- baseline (full-band onset envelope) vs the same pipeline with the onset
  envelope weighted toward the low register where the pulse lives,
- the reference tempo range and tempo-octave accuracy,
- the diagnostic that matters: F-measure at +-70 ms (MIREX) is harsh for live
  drumming, so the error distribution is reported too.

The band center is a parameter; 60 Hz / 2 octaves was chosen on this set (the
optimum is flat between 50 and 60 Hz), so treat it as tuned, not universal.

Usage: python experiments/07_candombe.py [/path/to/audio_dir] [/path/to/ann_dir]
Writes experiments/results/07_candombe.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beatflow import analyze_beats, beat_metrics, load_audio, onset_envelope  # noqa: E402

AUDIO = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "Downloads/candombe_audio"
ANN = (
    Path(sys.argv[2])
    if len(sys.argv) > 2
    else Path.home() / "Downloads/candombe_annotations/without_bar_number"
)
RESULTS = ROOT / "experiments" / "results"
SR = 22050
BAND_HZ = 60.0
BAND_OCT = 2.0


def run_track(audio: Path, ann: Path, band: float | None) -> dict:
    y, sr = load_audio(str(audio), sr=SR)
    ref = np.loadtxt(ann)[:, 0]
    env, fps = onset_envelope(y, sr, band_center_hz=band)
    res = analyze_beats(env, fps)
    m = beat_metrics(res["beats"], ref)
    m150 = beat_metrics(res["beats"], ref, tol=0.15)
    near = np.array([res["beats"][np.argmin(np.abs(res["beats"] - r))] for r in ref])
    return {
        "ref_bpm": float(60.0 / np.median(np.diff(ref))),
        "est_bpm": res["bpm"],
        "n_ref": int(len(ref)),
        "n_est": int(len(res["beats"])),
        "f_measure": m["f_measure"],
        "p_score": m["p_score"],
        "cemgil": m["cemgil"],
        "mae": m["mae"],
        "f_measure_150ms": m150["f_measure"],
        "nearest_median_abs_ms": float(1000 * np.median(np.abs(near - ref))),
        "ref_ibi_std": float(np.std(np.diff(ref))),
    }


def summarize(rows: dict) -> dict:
    f = np.array([r["f_measure"] for r in rows.values()])
    oct_ok = np.mean(
        [abs(np.log2(r["est_bpm"] / r["ref_bpm"])) < 0.05 for r in rows.values()]
    )
    return {
        "f_measure": float(f.mean()),
        "f_measure_median": float(np.median(f)),
        "f_measure_150ms": float(np.mean([r["f_measure_150ms"] for r in rows.values()])),
        "p_score": float(np.mean([r["p_score"] for r in rows.values()])),
        "cemgil": float(np.mean([r["cemgil"] for r in rows.values()])),
        "mae": float(np.nanmean([r["mae"] for r in rows.values()])),
        "nearest_median_abs_ms": float(
            np.median([r["nearest_median_abs_ms"] for r in rows.values()])
        ),
        "tempo_octave_acc": float(oct_ok),
        "n_tracks": int(len(rows)),
        "n_tracks_f_above_0.8": int((f > 0.8).sum()),
    }


def main() -> None:
    files = sorted(AUDIO.glob("*.flac"))
    if not files:
        raise SystemExit(f"no .flac files in {AUDIO}")
    out = {}
    for label, band in (("baseline", None), ("low_band", BAND_HZ)):
        rows = {}
        for f in files:
            ann = ANN / (f.stem + ".beats")
            if not ann.exists():
                ann = ANN / (f.stem + ".csv")
            rows[f.stem] = run_track(f, ann, band)
        out[label] = {"per_track": rows, "aggregate": summarize(rows)}
        a = out[label]["aggregate"]
        print(
            f"{label:9s} F={a['f_measure']:.3f} (median {a['f_measure_median']:.3f}) "
            f"F@150ms={a['f_measure_150ms']:.3f} P={a['p_score']:.3f} "
            f"Cemgil={a['cemgil']:.3f} octave={a['tempo_octave_acc']:.2f} "
            f"F>0.8 {a['n_tracks_f_above_0.8']}/{a['n_tracks']}",
            flush=True,
        )

    b, l = out["baseline"]["aggregate"], out["low_band"]["aggregate"]
    print(
        f"\nlow-band weighting: F {b['f_measure']:.3f} -> {l['f_measure']:.3f} "
        f"(+{l['f_measure'] - b['f_measure']:.3f}), "
        f"F>0.8 {b['n_tracks_f_above_0.8']} -> {l['n_tracks_f_above_0.8']} tracks"
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "07_candombe.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"wrote {RESULTS / '07_candombe.json'}")


if __name__ == "__main__":
    main()
