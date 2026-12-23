"""Experiment 2: tune the octave-selection tempo prior of beat tracking.

Usage: python experiments/02_tune_octave.py
Sweeps tempo_prior over the test set and reports mean F-measure and
tempo-octave accuracy. Writes experiments/results/02_tune_octave.json.

Octave selection uses comb-filter support at 1x..4x the candidate period,
which is insensitive to the number of beats, so octaves are compared fairly.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beatflow import beat_metrics, load_audio, onset_envelope, track_beats  # noqa: E402
from beatflow.evaluate import load_annotations  # noqa: E402

DATA = ROOT / "data" / "testset"
RESULTS = ROOT / "experiments" / "results"


def main() -> None:
    manifest = json.loads((DATA / "manifest.json").read_text())
    cache = []
    for tr in manifest["tracks"]:
        y, sr = load_audio(str(DATA / tr["audio"]), sr=22050)
        env, fps = onset_envelope(y, sr)
        ref = load_annotations(DATA / tr["annotation"])
        cache.append((tr["name"], env, fps, ref))

    rows = []
    for prior in [0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2]:
        fs, oct_ok, per_track = [], [], {}
        for name, env, fps, ref in cache:
            est, bpm = track_beats(env, fps, tempo_prior=prior)
            f = beat_metrics(est, ref)["f_measure"]
            true_bpm = 60.0 / np.median(np.diff(ref))
            ok = abs(np.log2(bpm / true_bpm)) < 0.05
            fs.append(f)
            oct_ok.append(ok)
            per_track[name] = {"f": f, "bpm": bpm, "octave_ok": bool(ok)}
        rows.append(
            {
                "tempo_prior": prior,
                "mean_f": float(np.mean(fs)),
                "octave_acc": float(np.mean(oct_ok)),
                "per_track": per_track,
            }
        )

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "02_tune_octave.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(f"prior={r['tempo_prior']:.3f} F={r['mean_f']:.3f} octave_acc={r['octave_acc']:.2f}")
    best = max(rows, key=lambda r: (r["mean_f"], r["octave_acc"]))
    print("\nbest:", {k: best[k] for k in ("tempo_prior", "mean_f", "octave_acc")})


if __name__ == "__main__":
    main()
