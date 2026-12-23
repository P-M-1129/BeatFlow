"""Experiment 6: eligibility and stereo.

Part A - eligibility. The test set only contains steady-pulse music, so this
experiment adds synthetic *hard cases* built from the same synth: a rubato
track (tempo wanders continuously), a free/ambient track (noise + random
events, no pulse), an accelerando, and a track with a long silent section.
Each is classified by ``beatflow.eligibility`` and, when eligible, tracked.

Part B - stereo. The pipeline analyzes mono, but input is often stereo. This
checks that downmixing does not destroy the beat: identical channels,
anti-phase channels (which plain averaging cancels to silence), drums on one
channel only, and a panned mix. It also confirms what the rendering keeps.

Usage: python experiments/06_eligibility_stereo.py
Writes experiments/results/06_eligibility_stereo.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beatflow import (  # noqa: E402
    analyze_beats,
    assess,
    beat_metrics,
    load_audio,
    onset_envelope,
    track_at_level,
)
from beatflow.dataset import synth_track  # noqa: E402
from beatflow.evaluate import load_annotations  # noqa: E402

DATA = ROOT / "data" / "testset"
TMP = ROOT / "experiments" / "output"
RESULTS = ROOT / "experiments" / "results"
SR = 22050


def _rubato(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Tempo wanders continuously (+-12 %) via a slow sine."""
    y, beats = synth_track(bpm=100.0, duration=26.0, seed=seed)
    n = len(y)
    t = np.arange(n) / SR
    # resample position with a sinusoidal warp => continuous tempo change
    warp = t + 0.9 * np.sin(2 * np.pi * t / 13.0) / (2 * np.pi) * 0.12 * 13.0
    warp = np.clip(warp, 0, t[-1])
    out = np.interp(warp, t, y).astype(np.float32)
    # beats are no longer exact, but the point is classification, not scoring
    return out, beats


def _ambient(seed: int = 1, duration: float = 26.0) -> np.ndarray:
    """Noise bed + sparse random tones: no pulse at all."""
    rng = np.random.default_rng(seed)
    n = int(duration * SR)
    t = np.arange(n) / SR
    y = 0.05 * rng.standard_normal(n)
    y += 0.1 * np.sin(2 * np.pi * 110 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.07 * t))
    for at in rng.uniform(0, duration, 25):
        i = int(at * SR)
        dur = int(SR * rng.uniform(0.4, 1.5))
        f = rng.uniform(200, 900)
        tt = np.arange(min(dur, n - i)) / SR
        y[i : i + len(tt)] += 0.2 * np.sin(2 * np.pi * f * tt) * np.exp(-2 * tt)
    return (0.9 * y / np.abs(y).max()).astype(np.float32)


def _accelerando() -> np.ndarray:
    """Pulse accelerates from 80 to 170 BPM: a pulse, but never a steady one."""
    y, _ = synth_track(bpm=80.0, duration=30.0, drift=1.1, seed=2)
    return y


def _silent_gap() -> np.ndarray:
    """Steady pulse with a 10 s silent section (coverage test)."""
    y, _ = synth_track(bpm=110.0, duration=30.0, seed=3)
    a, b = int(8 * SR), int(18 * SR)
    y = y.copy()
    y[a:b] = 0
    return y


def part_a() -> dict:
    manifest = json.loads((DATA / "manifest.json").read_text())
    rows = {}

    for tr in manifest["tracks"]:
        y, sr = load_audio(str(DATA / tr["audio"]), sr=SR)
        env, fps = onset_envelope(y, sr)
        a = assess(env, fps)
        rows[tr["name"]] = {
            "kind": "steady (annotated)",
            "status": a["status"],
            "reasons": a["reasons"],
            "support": a["support"],
            "stability": a["stability"],
            "coverage": a["coverage"],
            "bpm": a["bpm"],
        }

    hard = {
        "rubato": _rubato(),
        "ambient_free": (_ambient(), None),
        "accelerando": (_accelerando(), None),
        "silent_gap": (_silent_gap(), None),
    }
    for name, (y, _) in hard.items():
        env, fps = onset_envelope(y, SR)
        a = assess(env, fps)
        rows[name] = {
            "kind": "hard case",
            "status": a["status"],
            "reasons": a["reasons"],
            "support": a["support"],
            "stability": a["stability"],
            "coverage": a["coverage"],
            "bpm": a["bpm"],
        }
    return rows


def part_b() -> dict:
    y, sr = load_audio(str(DATA / "steady_120.wav"), sr=SR)
    ref = load_annotations(DATA / "steady_120.beats.json")
    t = np.arange(len(y)) / sr
    pad = 0.2 * np.sin(2 * np.pi * 330 * t)
    variants = {
        "dual mono": np.stack([y, y], axis=1),
        "anti-phase": np.stack([y, -y], axis=1),
        "pad anti-phase (drums in phase)": np.stack([y + pad, y - pad], axis=1),
        "drums on left channel only": np.stack([y, np.zeros_like(y)], axis=1),
        "panned (L/R different content)": np.stack(
            [y + 0.3 * pad, y - 0.1 * pad], axis=1
        ),
    }
    rows = {}
    for name, st in variants.items():
        path = TMP / "_stereo_tmp.wav"
        st = (st / max(1.0, float(np.abs(st).max()))).astype(np.float32)
        sf.write(path, st, sr)
        mono, _ = load_audio(str(path), sr=sr)
        env, fps = onset_envelope(mono, sr)
        res = analyze_beats(env, fps)
        m = beat_metrics(res["beats"], ref)
        rows[name] = {
            "mono_peak": float(np.abs(mono).max()),
            "stereo_peak": float(np.abs(st).max()),
            "bpm": res["bpm"],
            "f_measure": m["f_measure"],
            "mae": m["mae"],
        }
    path.unlink(missing_ok=True)
    return rows


def main() -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    a, b = part_a(), part_b()

    print("== eligibility ==")
    print(f"{'track':16s} {'kind':18s} {'status':12s} {'sup':>5s} {'stab':>6s} {'cov':>5s}  reasons")
    for name, r in a.items():
        print(
            f"{name:16s} {r['kind']:18s} {r['status']:12s} {r['support']:5.2f} "
            f"{r['stability']:6.3f} {r['coverage']:5.2f}  {'; '.join(r['reasons'])}"
        )

    print("\n== stereo downmix ==")
    print(f"{'variant':32s} {'peak':>6s} {'bpm':>7s} {'F':>6s} {'MAE(ms)':>8s}")
    for name, r in b.items():
        print(
            f"{name:32s} {r['mono_peak']:6.2f} {r['bpm']:7.1f} "
            f"{r['f_measure']:6.3f} {1000 * r['mae']:8.1f}"
        )

    (RESULTS / "06_eligibility_stereo.json").write_text(
        json.dumps({"eligibility": a, "stereo": b}, indent=1, default=float)
    )
    print(f"\nwrote {RESULTS / '06_eligibility_stereo.json'}")


if __name__ == "__main__":
    main()
