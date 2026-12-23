"""Experiment 8: two-band strategy - level from full band, phase from low band.

Experiment 7 showed the tension: the low band (60 Hz) tracks Candombe's pulse
phase well but often locks one octave low (tempo-octave accuracy 0.83), while
the full band picks the right level (0.97) but places beats poorly (F 0.571).
Neither band alone is good at both.

They are complementary because they see different things:

- the *full* band contains all the drums, so it hears the complete rhythmic
  pattern and is the better judge of which level the pattern is at,
- the *low* band is dominated by the big piano drum, which marks the tactus,
  so it places beats on the pulse rather than on the chico/repique figures.

So: choose the level from the full band, then track at that level on the low
band. This experiment compares four combinations on the Candombe dataset:

    low only | full only | full level + low tracking | low level + full tracking

Usage: python experiments/08_two_band.py [audio_dir] [ann_dir]
Writes experiments/results/08_two_band.json.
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


def main() -> None:
    files = sorted(AUDIO.glob("*.flac"))
    if not files:
        raise SystemExit(f"no .flac files in {AUDIO}")

    strategies = ("low only", "full only", "full level + low tracking", "low level + full tracking")
    per = {k: [] for k in strategies}
    rows = {}

    for f in files:
        ann = ANN / (f.stem + ".beats")
        if not ann.exists():
            ann = ANN / (f.stem + ".csv")
        ref = np.loadtxt(ann)[:, 0]
        y, sr = load_audio(str(f), sr=SR)
        low, fl = onset_envelope(y, sr, band_center_hz=BAND_HZ)
        full, ff = onset_envelope(y, sr)

        a_low = analyze_beats(low, fl)
        a_full = analyze_beats(full, ff)
        # level chosen on one band, tracked on the other
        a_fl = analyze_beats(low, fl, bpm=a_full["bpm"])
        a_lf = analyze_beats(full, ff, bpm=a_low["bpm"])

        out = {
            "ref_bpm": float(60.0 / np.median(np.diff(ref))),
            "low only": {"bpm": a_low["bpm"], "f": beat_metrics(a_low["beats"], ref)["f_measure"]},
            "full only": {"bpm": a_full["bpm"], "f": beat_metrics(a_full["beats"], ref)["f_measure"]},
            "full level + low tracking": {
                "bpm": a_fl["bpm"],
                "f": beat_metrics(a_fl["beats"], ref)["f_measure"],
            },
            "low level + full tracking": {
                "bpm": a_lf["bpm"],
                "f": beat_metrics(a_lf["beats"], ref)["f_measure"],
            },
        }
        rows[f.stem] = out
        for k in strategies:
            per[k].append((out["ref_bpm"], out[k]["bpm"], out[k]["f"]))
        print(f"{f.stem:32s} ref {out['ref_bpm']:6.1f}  " + "  ".join(f"{k.split()[0]}:{out[k]['f']:.2f}" for k in strategies), flush=True)

    print(f"\n{'strategy':28s} {'octave acc':>11s} {'mean F':>7s} {'F>0.8':>7s}")
    agg = {}
    for k in strategies:
        v = np.array(per[k])
        oct_acc = float(np.mean(np.abs(np.log2(v[:, 1] / v[:, 0])) < 0.05))
        agg[k] = {
            "tempo_octave_acc": oct_acc,
            "f_measure": float(v[:, 2].mean()),
            "n_f_above_0.8": int((v[:, 2] > 0.8).sum()),
            "n_tracks": int(len(v)),
        }
        print(f"{k:28s} {oct_acc:11.2f} {v[:, 2].mean():7.3f} {(v[:, 2] > 0.8).sum():4d}/{len(v)}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "08_two_band.json").write_text(
        json.dumps({"aggregate": agg, "per_track": rows}, indent=1, default=float)
    )
    print(f"\nwrote {RESULTS / '08_two_band.json'}")


if __name__ == "__main__":
    main()
