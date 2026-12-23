"""Experiment 3: temporal mapping validation.

For every test track, map the interpreted beats onto several fixed target
BPMs and validate ordering, constant spacing and monotonic correspondence.
Also reports the per-interval stretch factors (how much audio must change).

Usage: python experiments/03_mapping.py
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
    load_audio,
    map_to_fixed_bpm,
    onset_envelope,
    validate_mapping,
)

DATA = ROOT / "data" / "testset"
RESULTS = ROOT / "experiments" / "results"
TARGETS = [90.0, 120.0, 150.0]


def main() -> None:
    manifest = json.loads((DATA / "manifest.json").read_text())
    out = {}
    for tr in manifest["tracks"]:
        y, sr = load_audio(str(DATA / tr["audio"]), sr=22050)
        env, fps = onset_envelope(y, sr)
        res = analyze_beats(env, fps)
        beats = res["beats"]
        out[tr["name"]] = {"src_bpm": res["bpm"], "n_beats": len(beats), "targets": {}}
        for bpm in TARGETS:
            v = validate_mapping(beats, bpm)
            tgt = map_to_fixed_bpm(beats, bpm)
            factors = 60.0 / bpm / np.diff(beats) if len(beats) > 1 else []
            out[tr["name"]]["targets"][str(bpm)] = {
                "ok": v["ok"],
                "issues": v["issues"],
                "period": v["period"],
                "duration": float(tgt[-1] - tgt[0]) if len(tgt) else 0.0,
                "factor_min": float(np.min(factors)) if len(factors) else 1.0,
                "factor_max": float(np.max(factors)) if len(factors) else 1.0,
            }
        print(f"{tr['name']:12s} src {res['bpm']:6.1f} BPM, {len(beats):3d} beats")
        for bpm in TARGETS:
            d = out[tr["name"]]["targets"][str(bpm)]
            print(
                f"   -> {bpm:5.1f} BPM  ok={d['ok']}  stretch "
                f"[{d['factor_min']:.3f}, {d['factor_max']:.3f}]"
            )
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "03_mapping.json").write_text(json.dumps(out, indent=1))
    print(f"\nwrote {RESULTS / '03_mapping.json'}")


if __name__ == "__main__":
    main()
