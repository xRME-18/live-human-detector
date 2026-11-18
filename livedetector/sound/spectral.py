"""Per-frame spectral measures of the remote channel, used by the music and tone rules.

STFT: 512-point Hann window (64 ms), 400-sample hop (50 ms), centred so that STFT frames 2i and 2i+1 fall inside
0.1 s frame i. Ported unchanged from the research front end (code_acoustic/spectral.py).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter

from ..config import SAMPLE_RATE

NFFT = 512
STEP = 400
BIN_HZ = SAMPLE_RATE / NFFT
BAND_HZ = (150.0, 3600.0)
STABLE_SPAN = 2                 # a stable peak persists (+-1 bin) over STFT frames t-2 .. t+2 (250 ms)


def stft_power(channel: np.ndarray, frame_count: int) -> np.ndarray:
    """Power spectrogram, shape (2 * frame_count, bins inside BAND_HZ)."""
    centres = 200 + STEP * np.arange(2 * frame_count)
    padded = np.pad(channel, (NFFT // 2, NFFT))
    window = np.hanning(NFFT).astype(np.float32)
    lo, hi = int(BAND_HZ[0] / BIN_HZ), int(BAND_HZ[1] / BIN_HZ) + 1
    out = np.empty((len(centres), hi - lo), dtype=np.float32)
    step = 8192
    offsets = np.arange(NFFT)
    for begin in range(0, len(centres), step):
        index = centres[begin:begin + step, None] + offsets[None, :]
        spectrum = np.fft.rfft(padded[index] * window, axis=1)
        out[begin:begin + step] = (np.abs(spectrum[:, lo:hi]) ** 2).astype(np.float32)
    return out


def top_two_peak_share(power: np.ndarray, guard: int = 4) -> np.ndarray:
    """Per row: energy share within +-2 bins of the two strongest peaks (separated by > guard bins)."""
    work = power.copy()
    total = power.sum(axis=1) + 1e-12
    rows = np.arange(len(power))
    width = power.shape[1]
    shares = []
    for _ in range(2):
        peak = work.argmax(axis=1)
        band_energy = np.zeros(len(power))
        for offset in range(-2, 3):
            inside = (peak + offset >= 0) & (peak + offset < width)
            band_energy += power[rows, np.clip(peak + offset, 0, width - 1)] * inside
        shares.append(band_energy / total)
        for offset in range(-guard, guard + 1):
            work[rows, np.clip(peak + offset, 0, width - 1)] = 0.0
    return np.stack(shares, 1).sum(1)


def stable_peak_share(power: np.ndarray) -> np.ndarray:
    """Energy share in spectral peaks that persist (+-1 bin) over STFT frames t-2 .. t+2. Sustained notes score
    high; speech harmonics glide with pitch and score lower."""
    level = 10 * np.log10(power + 1e-10)
    smooth = median_filter(level, size=(1, 15), mode="nearest")
    is_peak = (level > np.roll(level, 1, 1)) & (level > np.roll(level, -1, 1)) & (level - smooth > 8)
    widened = is_peak | np.roll(is_peak, 1, 1) | np.roll(is_peak, -1, 1)
    persistent = is_peak.copy()
    for shift in range(1, STABLE_SPAN + 1):
        persistent &= np.roll(widened, shift, 0) & np.roll(widened, -shift, 0)
    near = persistent | np.roll(persistent, 1, 1) | np.roll(persistent, -1, 1)
    return ((power * near).sum(1) / (power.sum(1) + 1e-12)).astype(np.float32)


def spectral_flatness(power: np.ndarray) -> np.ndarray:
    return (np.exp(np.log(power + 1e-10).mean(1)) / (power.mean(1) + 1e-10)).astype(np.float32)


def pair_mean(values: np.ndarray) -> np.ndarray:
    return values.reshape(-1, 2, *values.shape[1:]).mean(axis=1)


def spectral_frames(channel: np.ndarray, frame_count: int) -> dict[str, np.ndarray]:
    """stable_peak, flatness and top2_share per 0.1 s frame (float32)."""
    power = stft_power(channel, frame_count)
    return dict(stable_peak=pair_mean(stable_peak_share(power)).astype(np.float32),
                flatness=pair_mean(spectral_flatness(power)).astype(np.float32),
                top2_share=pair_mean(top_two_peak_share(power)).astype(np.float32))
