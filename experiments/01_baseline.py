"""Experiment 1: baseline evaluation of beat tracking on the synthetic test set.

Usage: python experiments/01_baseline.py
Writes experiments/results/01_baseline.json and prints a summary table.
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
    evaluate_dataset,
    load_audio,
    onset_envelope,
    track_beats,
    beat_metrics,
)
from beatflow.dataset import build_test_set  # noqa: E402
from beatflow.evaluate import load_annotations  # noqa: E402

DATA = ROOT / "data" / "testset"
RESULTS = ROOT / "experiments" / "results"


def run_track(audio_path: Path, ann_path: Path, mode: str) -> dict:
    y, sr = load_audio(str(audio_path), sr=22050)
    env, fps = onset_envelope(y, sr)
    ref = load_annotations(ann_path)
    if mode == "baseline":
        est, _ = track_beats(env, fps)
    elif mode == "interpret":
        est = analyze_beats(env, fps)["beats"]
    else:
        raise ValueError(mode)
    return beat_metrics(est, ref)


def main() -> None:
    manifest_path = build_test_set(DATA)
    manifest = json.loads(manifest_path.read_text())
    RESULTS.mkdir(parents=True, exist_ok=True)

    out = {}
    for mode in ("baseline", "interpret"):
        per_track = {}
        for tr in manifest["tracks"]:
            m = run_track(DATA / tr["audio"], DATA / tr["annotation"], mode)
            per_track[tr["name"]] = m
        agg = evaluate_dataset(list(per_track.values()))
        out[mode] = {"per_track": per_track, "aggregate": agg}
        print(f"\n== {mode} ==")
        print(f"{'track':12s} {'F':>6s} {'P':>6s} {'Cemgil':>7s} {'MAE(ms)':>8s}")
        for name, m in per_track.items():
            print(
                f"{name:12s} {m['f_measure']:6.3f} {m['p_score']:6.3f} "
                f"{m['cemgil']:7.3f} {1000 * m['mae']:8.1f}"
            )
        print(
            f"{'MEAN':12s} {agg['f_measure']:6.3f} {agg['p_score']:6.3f} "
            f"{agg['cemgil']:7.3f} {1000 * agg['mae']:8.1f}"
        )

    (RESULTS / "01_baseline.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"\nwrote {RESULTS / '01_baseline.json'}")


if __name__ == "__main__":
    main()
