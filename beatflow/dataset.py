"""Synthetic test-set generation with exact reference beat annotations.

Real annotated music is not redistributable, so the reproducible test set is
synthesized: drum patterns (kick/snare/hat) plus bass and chord tones at a
known tempo, optionally with tempo drift, swing and an intro. Reference beat
times are exact by construction.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .io_audio import save_audio

SR = 22050


def _click(sr: int, dur: float, freq: float, decay: float = 40.0) -> np.ndarray:
    t = np.arange(int(sr * dur)) / sr
    env = np.exp(-decay * t)
    return (np.sin(2 * np.pi * freq * t) * env).astype(np.float32)


def _kick(sr):  # noqa: ANN001
    t = np.arange(int(sr * 0.25)) / sr
    freq = 120 * np.exp(-18 * t) + 45
    env = np.exp(-12 * t)
    return (np.sin(2 * np.pi * np.cumsum(freq) / sr) * env).astype(np.float32)


def _snare(sr):  # noqa: ANN001
    t = np.arange(int(sr * 0.18)) / sr
    rng = np.random.default_rng(1)
    noise = rng.standard_normal(len(t))
    tone = np.sin(2 * np.pi * 190 * t) * 0.4
    env = np.exp(-24 * t)
    return ((noise * 0.7 + tone) * env).astype(np.float32)


def _hat(sr):  # noqa: ANN001
    t = np.arange(int(sr * 0.05)) / sr
    rng = np.random.default_rng(2)
    noise = np.diff(rng.standard_normal(len(t) + 1))
    env = np.exp(-90 * t)
    return (noise * env * 0.5).astype(np.float32)


def _add(buf: np.ndarray, sound: np.ndarray, at: int, gain: float = 1.0) -> None:
    end = min(len(buf), at + len(sound))
    if end > at:
        buf[at:end] += gain * sound[: end - at]


def synth_track(
    bpm: float,
    duration: float = 30.0,
    intro: float = 1.0,
    drift: float = 0.0,
    swing: float = 0.0,
    seed: int = 0,
    sr: int = SR,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a drum+bass track and its reference beat times.

    ``drift``: relative tempo drift over the track (e.g. 0.03 = +3 %).
    ``swing``: off-beat displacement as a fraction of a beat (0 to 0.5).
    Returns (audio, beat_times).
    """
    rng = np.random.default_rng(seed)
    n = int(duration * sr)
    buf = np.zeros(n, dtype=np.float32)
    kick, snare, hat = _kick(sr), _snare(sr), _hat(sr)

    beats = []
    t = intro
    k = 0
    while t < duration - 1.0:
        beats.append(t)
        # instantaneous period with linear drift
        frac = t / duration
        cur_bpm = bpm * (1.0 + drift * frac)
        period = 60.0 / cur_bpm
        at = int(round(t * sr))
        # downbeat-ish pattern: kick on 0, snare on 1 (in beats), hats on 8ths
        if k % 4 == 0:
            _add(buf, kick, at, 0.9)
        if k % 4 == 2:
            _add(buf, snare, at, 0.7)
        _add(buf, hat, at, 0.35)
        # swung off-beat eighth
        off = t + period * (0.5 + swing * 0.5)
        if off < duration:
            _add(buf, hat, int(round(off * sr)), 0.22)
        # bass note per bar, root changes each bar
        if k % 4 == 0:
            root = [55.0, 65.4, 49.0, 73.4][(k // 4) % 4]
            tt = np.arange(int(period * 4 * sr)) / sr
            bass = np.sin(2 * np.pi * root * tt) * np.exp(-1.5 * tt) * 0.25
            _add(buf, bass.astype(np.float32), at, 1.0)
        t += period
        k += 1
    # light noise floor
    buf += (0.002 * rng.standard_normal(n)).astype(np.float32)
    peak = np.max(np.abs(buf))
    if peak > 0:
        buf *= 0.9 / peak
    return buf, np.array(beats, dtype=np.float64)


# name -> synth parameters (tempo, duration, intro, drift, swing)
TEST_SET: dict[str, dict] = {
    "steady_120": dict(bpm=120.0, duration=24.0),
    "steady_90": dict(bpm=90.0, duration=24.0, seed=3),
    "steady_140": dict(bpm=140.0, duration=24.0, seed=5),
    "slow_70": dict(bpm=70.0, duration=26.0, seed=7),
    "intro_100": dict(bpm=100.0, duration=24.0, intro=3.0, seed=9),
    "drift_110": dict(bpm=110.0, duration=26.0, drift=0.05, seed=11),
    "swing_125": dict(bpm=125.0, duration=24.0, swing=0.3, seed=13),
}


def build_test_set(out_dir: str | Path, sr: int = SR) -> Path:
    """Write WAV files + JSON annotations + manifest. Returns the manifest path."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"sample_rate": sr, "tracks": []}
    for name, params in TEST_SET.items():
        audio, beats = synth_track(sr=sr, **params)
        wav = out / f"{name}.wav"
        ann = out / f"{name}.beats.json"
        save_audio(str(wav), audio, sr)
        ann.write_text(json.dumps({"beats": beats.tolist()}, indent=1))
        manifest["tracks"].append(
            {
                "name": name,
                "audio": wav.name,
                "annotation": ann.name,
                "params": params,
            }
        )
    path = out / "manifest.json"
    path.write_text(json.dumps(manifest, indent=1))
    return path
