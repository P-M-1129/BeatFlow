"""Audio I/O: decoding (soundfile, ffmpeg fallback), resampling and writing."""

from __future__ import annotations

import shutil
import subprocess
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def _load_ffmpeg(path: str, sr: int | None, mono: bool) -> tuple[np.ndarray, int]:
    """Decode any format ffmpeg understands (mp3, m4a, ...) via a raw f32 pipe."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            f"Cannot decode {path!r}: soundfile failed and ffmpeg is not installed."
        )
    target_sr = sr or 44100
    channels = 1 if mono else 2
    cmd = [
        "ffmpeg", "-v", "quiet", "-i", path,
        "-f", "f32le", "-acodec", "pcm_f32le",
        "-ac", str(channels), "-ar", str(target_sr), "-",
    ]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    data = np.frombuffer(raw, dtype="<f4")
    if channels > 1:
        data = data.reshape(-1, channels)
    return data.astype(np.float32), target_sr


def to_mono(data: np.ndarray, corr_threshold: float = -0.7) -> np.ndarray:
    """Downmix (n, channels) to mono without phase cancellation.

    Averaging channels cancels out-of-phase content, a common stereo trick for
    wide pads and drum overheads. A channel is therefore subtracted instead of
    added when it is *strongly* anti-correlated with the first channel
    (normalized correlation below ``corr_threshold``); weakly negative
    correlation is left alone, because a mix whose pad is anti-phase but whose
    drums are in-phase must not be polarity-flipped as a whole.
    """
    data = np.asarray(data)
    if data.ndim == 1 or data.shape[1] == 1:
        return np.asarray(data, dtype=np.float32).reshape(-1)
    ref = data[:, 0].astype(np.float64)
    ref_n = np.linalg.norm(ref) + 1e-12
    out = ref.copy()
    for c in range(1, data.shape[1]):
        ch = data[:, c].astype(np.float64)
        corr = float(np.dot(ref, ch)) / (ref_n * (np.linalg.norm(ch) + 1e-12))
        out += ch if corr >= corr_threshold else -ch
    return (out / data.shape[1]).astype(np.float32)


def load_audio(
    path: str, sr: int | None = None, mono: bool = True
) -> tuple[np.ndarray, int]:
    """Load an audio file as float32.

    Returns (samples, sample_rate). If ``sr`` is given the signal is resampled.
    Multi-channel input is averaged to mono when ``mono`` is True.
    """
    try:
        data, native_sr = sf.read(path, always_2d=False, dtype="float32")
    except Exception:
        data, native_sr = _load_ffmpeg(path, sr, mono)

    if data.ndim > 1:
        data = to_mono(data) if mono else data
    if sr is not None and native_sr != sr:
        g = gcd(int(sr), int(native_sr))
        data = resample_poly(data, sr // g, native_sr // g, axis=0).astype(np.float32)
        native_sr = sr
    return np.ascontiguousarray(data, dtype=np.float32), int(native_sr)


def save_audio(path: str, y: np.ndarray, sr: int, subtype: str = "PCM_16") -> None:
    """Write audio to disk, clipping to the valid float range first."""
    y = np.clip(np.asarray(y, dtype=np.float32), -1.0, 1.0)
    sf.write(path, y, sr, subtype=subtype)
