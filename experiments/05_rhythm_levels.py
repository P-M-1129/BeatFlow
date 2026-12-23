"""Experiment 5: rhythm levels.

A beat sequence is the same rhythmic structure seen at different levels:
70 BPM can also be read as 140 or 280. This experiment

1. enumerates the levels of every test track and their evidence,
2. compares the recommended level with the annotated tempo,
3. shows that a manual level choice re-derives the beat grid and the mapping
   consistently (same beats re-tracked at the chosen level, grid spacing
   exactly 60/bpm),
4. measures the F-measure of every level against the reference, so the reader
   can see what each interpretation costs.

Usage: python experiments/05_rhythm_levels.py
Writes experiments/results/05_rhythm_levels.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beatflow import (  # noqa: E402
    beat_metrics,
    load_audio,
    onset_envelope,
    recommend_level,
    track_at_level,
    validate_mapping,
)
from beatflow.evaluate import load_annotations  # noqa: E402

DATA = ROOT / "data" / "testset"
RESULTS = ROOT / "experiments" / "results"


def main() -> None:
    manifest = json.loads((DATA / "manifest.json").read_text())
    out = {}
    n_ok = 0
    for tr in manifest["tracks"]:
        y, sr = load_audio(str(DATA / tr["audio"]), sr=22050)
        env, fps = onset_envelope(y, sr)
        ref = load_annotations(DATA / tr["annotation"])
        true_bpm = float(tr["params"]["bpm"])

        rec = recommend_level(env, fps)
        ok = abs(np.log2(rec["bpm"] / true_bpm)) < 0.05
        n_ok += ok

        levels = {}
        for lvl in rec["levels"]:
            b = lvl["bpm"]
            res = track_at_level(env, fps, b)
            m = beat_metrics(res["beats"], ref)
            val = validate_mapping(res["beats"], b)
            levels[f"{b:.2f}"] = {
                "bpm": b,
                "score": lvl["score"],
                "evidence": lvl["evidence"],
                "n_beats": int(len(res["beats"])),
                "f_measure": m["f_measure"],
                "mae": m["mae"],
                "grid_period": val["period"],
                "grid_ok": val["ok"],
                "is_recommended": b == rec["bpm"],
                "is_annotation": abs(np.log2(b / true_bpm)) < 0.05,
            }
        out[tr["name"]] = {
            "true_bpm": true_bpm,
            "recommended_bpm": rec["bpm"],
            "recommend_ok": bool(ok),
            "levels": levels,
        }

        print(f"\n{tr['name']:11s} annotated {true_bpm:5.1f} BPM")
        print(f"  {'level':>8s} {'score':>7s} {'n':>4s} {'F':>6s} {'grid':>6s}  notes")
        for b, d in levels.items():
            tags = []
            if d["is_recommended"]:
                tags.append("recommended")
            if d["is_annotation"]:
                tags.append("annotated")
            print(
                f"  {d['bpm']:8.1f} {d['score']:+7.2f} {d['n_beats']:4d} "
                f"{d['f_measure']:6.3f} {str(d['grid_ok']):>6s}  {', '.join(tags)}"
            )

    print(f"\nrecommendation accuracy: {n_ok}/{len(manifest['tracks'])}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "05_rhythm_levels.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"wrote {RESULTS / '05_rhythm_levels.json'}")


if __name__ == "__main__":
    main()
