"""Onset strength envelope: mel-spectral flux with local-mean normalization."""

from __future__ import annotations

import numpy as np


def _mel_filterbank(n_mels: int, n_fft: int, sr: int) -> np.ndarray:
    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    max_mel = hz_to_mel(sr / 2)
    mels = np.linspace(hz_to_mel(30.0), max_mel, n_mels + 2)
    freqs = mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * freqs / sr).astype(int)
    bins = np.clip(bins, 0, n_fft // 2)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for i in range(n_mels):
        lo, mid, hi = bins[i], bins[i + 1], bins[i + 2]
        if mid == lo:
            mid = lo + 1
        if hi <= mid:
            hi = mid + 1
        fb[i, lo:mid] = np.linspace(0.0, 1.0, mid - lo, endpoint=False)
        fb[i, mid:hi] = np.linspace(1.0, 0.0, hi - mid, endpoint=False)
    return fb


def spectrogram(y: np.ndarray, sr: int, n_fft: int = 2048, hop: int = 512) -> np.ndarray:
    """Magnitude STFT, shape (n_frames, n_fft // 2 + 1).

    The signal is padded by ``n_fft // 2`` so that frame ``i`` is centered at
    time ``i * hop / sr`` exactly (no half-window offset).
    """
    win = np.hanning(n_fft).astype(np.float32)
    y = np.pad(y, (n_fft // 2, n_fft // 2))
    if len(y) < n_fft:
        y = np.pad(y, (0, n_fft - len(y)))
    n_frames = 1 + (len(y) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = y[idx] * win
    return np.abs(np.fft.rfft(frames, axis=1)).astype(np.float32)


def onset_envelope(
    y: np.ndarray,
    sr: int,
    hop: int = 512,
    n_fft: int = 2048,
    n_mels: int = 64,
    lag: int = 2,
) -> tuple[np.ndarray, float]:
    """Return (onset strength envelope, frame rate in Hz).

    The envelope is the half-wave-rectified difference of log-mel magnitudes
    (with a ``lag``-frame lookback, which suppresses vibrato and tremolo), then
    normalized to zero mean / unit variance over a moving window.
    """
    mag = spectrogram(y, sr, n_fft=n_fft, hop=hop)
    mel = mag @ _mel_filterbank(n_mels, n_fft, sr).T
    logmel = np.log1p(10.0 * mel)
    # increase relative to `lag` frames ago (suppresses vibrato/tremolo)
    diff = np.zeros_like(logmel)
    if lag > 0:
        diff[lag:] = logmel[lag:] - logmel[:-lag]
    env = np.maximum(diff, 0.0).sum(axis=1)

    # local mean normalization (subtract moving average of ~1 s)
    fps = sr / hop
    w = max(3, int(round(fps)))
    kernel = np.ones(w) / w
    local = np.convolve(env, kernel, mode="same")
    env = np.maximum(env - local, 0.0)
    std = env.std()
    if std > 1e-12:
        env = env / std
    return env.astype(np.float32), fps
