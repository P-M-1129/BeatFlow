"""Experiment 10: end-to-end on real music (Candombe -> fixed BPM).

The transformation was so far only validated on synthetic tracks. This runs
the full pipeline on real drumming and checks the SPEC acceptance criteria:

- mapping invariants (ordering, constant spacing, monotonic correspondence),
- duration against the mapped timeline,
- no clipping introduced,
- the *rendered* audio re-tracked: its beats must sit on the target grid,
- spectral similarity between source and rendered audio at corresponding
  positions (an objective quality proxy: drums have no stable pitch, so
  comparing log-magnitude spectra is more meaningful than an f0 estimate).

Usage: python experiments/10_real_end_to_end.py [audio_dir] [ann_dir]
Writes experiments/results/10_real_end_to_end.json and a few rendered WAVs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beatflow import (  # noqa: E402
    analyze_two_band,
    beat_metrics,
    load_audio,
    onset_envelope,
    render_fixed_bpm,
    save_audio,
    validate_mapping,
)
from beatflow.onset import spectrogram  # noqa: E402

AUDIO = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "Downloads/candombe_audio"
ANN = (
    Path(sys.argv[2])
    if len(sys.argv) > 2
    else Path.home() / "Downloads/candombe_annotations/without_bar_number"
)
RESULTS = ROOT / "experiments" / "results"
OUT = ROOT / "experiments" / "output"
SR = 22050
TARGETS = (100.0, 120.0)


def spectral_similarity(a: np.ndarray, b: np.ndarray, sr: int) -> float:
    """Correlation of mean log-magnitude spectra (1.0 = identical timbre mix)."""
    sa = np.log1p(spectrogram(a, sr)).mean(axis=0)
    sb = np.log1p(spectrogram(b, sr)).mean(axis=0)
    sa, sb = sa - sa.mean(), sb - sb.mean()
    den = np.linalg.norm(sa) * np.linalg.norm(sb)
    return float(np.dot(sa, sb) / den) if den > 0 else 0.0


def main() -> None:
    files = sorted(AUDIO.glob("*.flac"))
    if not files:
        raise SystemExit(f"no .flac files in {AUDIO}")
    OUT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    payload = {}
    for target in TARGETS:
        rows = {}
        for f in files:
            ann = ANN / (f.stem + ".beats")
            if not ann.exists():
                ann = ANN / (f.stem + ".csv")
            y, sr = load_audio(str(f), sr=SR)
            res = analyze_two_band(y, sr)
            beats = res["beats"]

            val = validate_mapping(beats, target)
            out = render_fixed_bpm(y, sr, beats, target)
            audio = out["audio"]

            # duration: lead-in + (n-1) target periods + tail at last rate
            period = 60.0 / target
            tail_in = max(0.0, len(y) / sr - beats[-1])
            tail_out = tail_in * period / max(beats[-1] - beats[-2], 1e-3)
            expected = beats[0] + (len(beats) - 1) * period + tail_out
            dur_err = abs(out["duration"] - expected) / expected

            # re-track the rendered audio and compare with its target grid
            env2, fps2 = onset_envelope(audio, sr)
            from beatflow import track_beats

            est2, _ = track_beats(env2, fps2, bpm=target)
            grid = np.arange(est2[0], est2[-1] + 1e-9, period) if len(est2) > 1 else np.array([])
            grid_f = beat_metrics(est2, grid)["f_measure"] if len(grid) else 0.0

            # quality proxy: compare the first 60 s, where both exist
            n_cmp = int(min(len(audio), len(y) * len(audio) / max(len(y), 1), 60 * sr))
            spec_sim = spectral_similarity(y[:n_cmp], audio[:n_cmp], sr)

            src_clip = int(np.sum(np.abs(y) >= 0.999))
            out_clip = int(np.sum(np.abs(audio) >= 0.999))

            rows[f.stem] = {
                "src_bpm": res["bpm"],
                "level_bpm": res["level_bpm"],
                "n_beats": int(len(beats)),
                "mapping_ok": val["ok"],
                "mapping_issues": val["issues"],
                "duration": out["duration"],
                "duration_expected": expected,
                "duration_rel_err": dur_err,
                "duration_ok": dur_err <= 0.02,
                "clipped_src": src_clip,
                "clipped_out": out_clip,
                "clip_ok": out_clip <= src_clip,
                "grid_f": grid_f,
                "spectral_similarity": spec_sim,
            }
            save_audio(str(OUT / f"{f.stem}_to_{int(target)}.wav"), audio, sr)
            print(
                f"{target:5.0f} {f.stem:30s} map={val['ok']} dur_err={100 * dur_err:5.2f}% "
                f"clip={out_clip:4d} gridF={grid_f:.3f} spec={spec_sim:.3f}",
                flush=True,
            )

        arr = rows
        agg = {
            "mapping_ok": all(r["mapping_ok"] for r in arr.values()),
            "duration_ok": all(r["duration_ok"] for r in arr.values()),
            "clip_ok": all(r["clip_ok"] for r in arr.values()),
            "max_duration_rel_err": float(max(r["duration_rel_err"] for r in arr.values())),
            "mean_grid_f": float(np.mean([r["grid_f"] for r in arr.values()])),
            "min_grid_f": float(np.min([r["grid_f"] for r in arr.values()])),
            "mean_spectral_similarity": float(
                np.mean([r["spectral_similarity"] for r in arr.values()])
            ),
            "n_tracks": len(arr),
        }
        payload[str(target)] = {"per_track": arr, "aggregate": agg}
        print(
            f"\n== target {target:.0f} BPM ==\n"
            f"mapping_ok={agg['mapping_ok']} duration_ok={agg['duration_ok']} "
            f"clip_ok={agg['clip_ok']}\n"
            f"max duration err={100 * agg['max_duration_rel_err']:.2f}%\n"
            f"re-tracked grid F: mean={agg['mean_grid_f']:.3f} min={agg['min_grid_f']:.3f}\n"
            f"spectral similarity: mean={agg['mean_spectral_similarity']:.3f}\n",
            flush=True,
        )

    (RESULTS / "10_real_end_to_end.json").write_text(
        json.dumps(payload, indent=1, default=float)
    )
    ok = all(
        v["aggregate"]["mapping_ok"]
        and v["aggregate"]["duration_ok"]
        and v["aggregate"]["clip_ok"]
        for v in payload.values()
    )
    print(f"ACCEPTANCE (mapping/duration/clipping): {'PASS' if ok else 'FAIL'}")
    print(f"wrote {RESULTS / '10_real_end_to_end.json'}")


if __name__ == "__main__":
    main()
