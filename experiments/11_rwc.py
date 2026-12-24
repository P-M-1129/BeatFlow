"""Experiment 11: RWC Music Database (cross-genre validation).

RWC is a 5-genre annotated collection (Popular, Classical, Jazz, Rock, World).
It lets us test the *scope* claims from eligibility.py against real music:

- which genres are eligible / conditional / excluded,
- whether eligibility status predicts the beat F-measure,
- whether the two-band strategy generalizes beyond Candombe/EDM,
- whether level recommendation avoids half/double-tempo errors.

Usage: python experiments/11_rwc.py [wav_root] [ann_root] [max_per_genre]
Writes experiments/results/11_rwc.json.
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
    analyze_two_band,
    assess,
    beat_metrics,
    load_audio,
    onset_envelope,
    recommend_level,
)

WAV = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "Downloads/RWC_OpenAccess_WAV"
ANN = (
    Path(sys.argv[2])
    if len(sys.argv) > 2
    else Path("/tmp/rwc_ann/rwc-annotations-main/01_annotations_preprocessed/beats")
)
MAX_PER_GENRE = int(sys.argv[3]) if len(sys.argv) > 3 else 20
RESULTS = ROOT / "experiments" / "results"
SR = 22050


def load_rwc_beats(path: Path) -> np.ndarray:
    """Semicolon-separated CSV: t;beat (beat=1 marks a downbeat)."""
    rows = [
        ln.split(";")
        for ln in path.read_text().splitlines()
        if ln.strip() and not ln.startswith("t;")
    ]
    return np.array([float(r[0]) for r in rows], dtype=np.float64)


def main() -> None:
    out = {}
    for genre in ("RWC-P", "RWC-C", "RWC-J", "RWC-R", "RWC-G"):
        wav_dir = WAV / genre
        ann_dir = ANN / genre
        if not wav_dir.exists() or not ann_dir.exists():
            continue
        ann_files = sorted(ann_dir.glob("*.csv"))[:MAX_PER_GENRE]
        rows = {}
        for af in ann_files:
            wf = wav_dir / (af.stem + ".wav")
            if not wf.exists():
                continue
            try:
                y, sr = load_audio(str(wf), sr=SR)
            except Exception as exc:  # noqa: BLE001
                rows[af.stem] = {"error": str(exc)}
                continue
            ref = load_rwc_beats(af)
            env, fps = onset_envelope(y, sr)
            diag = assess(env, fps)
            r_full = analyze_beats(env, fps)
            r_two = analyze_two_band(y, sr)
            rec = recommend_level(env, fps)
            true_bpm = 60.0 / np.median(np.diff(ref))
            rows[af.stem] = {
                "ref_bpm": float(true_bpm),
                "status": diag["status"],
                "reasons": diag["reasons"],
                "support": diag["support"],
                "stability": diag["stability"],
                "coverage": diag["coverage"],
                "full_bpm": r_full["bpm"],
                "two_band_bpm": r_two["bpm"],
                "level_bpm": rec["bpm"],
                "f_full": beat_metrics(r_full["beats"], ref)["f_measure"],
                "f_two": beat_metrics(r_two["beats"], ref)["f_measure"],
                "f_full_150": beat_metrics(r_full["beats"], ref, tol=0.15)["f_measure"],
                "oct_full": bool(abs(np.log2(r_full["bpm"] / true_bpm)) < 0.05),
                "oct_level": bool(abs(np.log2(rec["bpm"] / true_bpm)) < 0.05),
            }
        if rows:
            valid = [r for r in rows.values() if "f_full" in r]
            f_full = np.mean([r["f_full"] for r in valid])
            f_two = np.mean([r["f_two"] for r in valid])
            stats = {
                "n": len(valid),
                "f_full": float(f_full),
                "f_two": float(f_two),
                "f_full_150": float(np.mean([r["f_full_150"] for r in valid])),
                "oct_full": float(np.mean([r["oct_full"] for r in valid])),
                "oct_level": float(np.mean([r["oct_level"] for r in valid])),
                "status": {
                    s: int(sum(r["status"] == s for r in valid))
                    for s in ("eligible", "conditional", "excluded")
                },
            }
            out[genre] = {"aggregate": stats, "per_track": rows}
            print(
                f"{genre:7s} n={stats['n']:3d} F(full)={f_full:.3f} F(two)={f_two:.3f} "
                f"F@150={stats['f_full_150']:.3f} oct(full)={stats['oct_full']:.2f} "
                f"oct(lvl)={stats['oct_level']:.2f} "
                f"status={stats['status']}",
                flush=True,
            )

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "11_rwc.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"\nwrote {RESULTS / '11_rwc.json'}")


if __name__ == "__main__":
    main()
