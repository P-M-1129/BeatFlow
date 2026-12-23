"""Sample-based evaluation on the EDM drum set (TempoFlow EDM tech drum dataset).

The WAV archive is a 13 GB tar, so tracks are read directly from it instead of
being extracted. Annotations (JSON) give the tempo per track, which lets us
measure tempo-octave accuracy, the weak point on real music.

Usage: python experiments/09_edm_sample.py [n_tracks] [wav_tar] [json_dir]
"""

from __future__ import annotations

import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beatflow import (  # noqa: E402
    analyze_beats,
    analyze_two_band,
    beat_metrics,
    onset_envelope,
    recommend_level,
)

N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
WAV = Path(sys.argv[2]) if len(sys.argv) > 2 else Path.home() / "Downloads/edm_tech_drm_wav.tar"
JSON_DIR = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("/tmp/edm_json_all")
SR = 22050


def track_names(tar: tarfile.TarFile) -> list[str]:
    return [m.name for m in tar.getmembers() if m.name.endswith(".wav")]


def main() -> None:
    with tarfile.open(WAV) as tar:
        names = track_names(tar)
        # deterministic, evenly spread sample
        idx = np.linspace(0, len(names) - 1, N).astype(int)
        rows = []
        for i, n in enumerate(idx):
            name = names[n]
            stem = Path(name).stem
            ann_path = JSON_DIR / f"{stem}.json"
            if not ann_path.exists():
                continue
            ann = json.loads(ann_path.read_text())[stem]
            raw = tar.extractfile(name).read()
            y, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
            from beatflow import to_mono

            y = to_mono(y)
            if sr != SR:
                from scipy.signal import resample_poly

                from math import gcd

                g = gcd(SR, sr)
                y = resample_poly(y, SR // g, sr // g).astype(np.float32)
            ref_bpm = float(ann["tempo"])
            dur = len(y) / SR
            grid = np.arange(0, dur, 60.0 / ref_bpm)

            env, fps = onset_envelope(y, SR)
            r_full = analyze_beats(env, fps)
            r_two = analyze_two_band(y, SR)
            r_lvl = recommend_level(env, fps)
            rows.append(
                {
                    "name": stem,
                    "ref_bpm": ref_bpm,
                    "full_bpm": r_full["bpm"],
                    "two_band_bpm": r_two["bpm"],
                    "level_bpm": r_lvl["bpm"],
                    "full_f": beat_metrics(r_full["beats"], grid)["f_measure"],
                    "two_band_f": beat_metrics(r_two["beats"], grid)["f_measure"],
                }
            )
            if (i + 1) % 10 == 0:
                print(f"  {i + 1}/{N}", flush=True)

    r = rows
    oct_full = np.mean([abs(np.log2(x["full_bpm"] / x["ref_bpm"])) < 0.05 for x in r])
    oct_two = np.mean([abs(np.log2(x["two_band_bpm"] / x["ref_bpm"])) < 0.05 for x in r])
    oct_lvl = np.mean([abs(np.log2(x["level_bpm"] / x["ref_bpm"])) < 0.05 for x in r])
    half = np.mean([abs(np.log2(x["full_bpm"] / x["ref_bpm"]) + 1) < 0.05 for x in r])
    print(f"\nn={len(r)}  octave acc: full={oct_full:.2f} two-band={oct_two:.2f} level-recommend={oct_lvl:.2f}  (half-tempo errors of full: {half:.2f})")
    print(f"mean F: full={np.mean([x['full_f'] for x in r]):.3f} two-band={np.mean([x['two_band_f'] for x in r]):.3f}")
    out = ROOT / "experiments" / "results" / "09_edm_sample.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"n": len(r), "per_track": r}, indent=1, default=float))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
