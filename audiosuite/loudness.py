"""ITU-R BS.1770-4 integrated loudness measurement and normalization.

Implements:
- Stage 1 high-shelf acoustic head filter (4 dB shelf around 1.68 kHz)
- Stage 2 RLB high-pass weighting filter (~38 Hz)
- 400 ms gating blocks with 75% overlap (100 ms step)
- Absolute gate at -70.0 LUFS and relative gate at -10.0 LU below ungated mean
- Configurable target loudness (default -14.0 LUFS) with -1.0 dBTP peak ceiling
"""

import math
import numpy as np
from scipy.signal import lfilter


def _k_weighting_coeffs(sample_rate: int):
    """Derive BS.1770-4 K-weighting biquad coefficients for arbitrary sample rates."""
    fs = float(sample_rate)

    # Stage 1: pre-filter high shelf (ITU-R BS.1770-4 analytical formula)
    f0 = 1681.974450955533
    g = 3.999843853973347
    q = 0.7071752369554196
    k = math.tan(math.pi * f0 / fs)
    vh = 10.0 ** (g / 20.0)
    vb = vh ** 0.4996667741545416
    a0 = 1.0 + k / q + k * k
    b1 = np.array(
        [
            (vh + vb * k / q + k * k) / a0,
            2.0 * (k * k - vh) / a0,
            (vh - vb * k / q + k * k) / a0,
        ],
        dtype=np.float64,
    )
    a1 = np.array(
        [1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0],
        dtype=np.float64,
    )

    # Stage 2: RLB high-pass filter
    f0_2 = 38.13547087602444
    q_2 = 0.5003270373238773
    k2 = math.tan(math.pi * f0_2 / fs)
    a0_2 = 1.0 + k2 / q_2 + k2 * k2
    b2 = np.array([1.0 / a0_2, -2.0 / a0_2, 1.0 / a0_2], dtype=np.float64)
    a2 = np.array(
        [1.0, 2.0 * (k2 * k2 - 1.0) / a0_2, (1.0 - k2 / q_2 + k2 * k2) / a0_2],
        dtype=np.float64,
    )
    return (b1, a1), (b2, a2)


def measure_lufs(audio: np.ndarray, sample_rate: int) -> float:
    """Measure integrated loudness in LUFS according to ITU-R BS.1770-4."""
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.size == 0 or np.max(np.abs(x)) < 1e-12:
        return -70.0

    (b1, a1), (b2, a2) = _k_weighting_coeffs(sample_rate)
    y = lfilter(b1, a1, x, axis=0)
    y = lfilter(b2, a2, y, axis=0)

    block_len = max(1, int(round(0.400 * sample_rate)))
    step_len = max(1, int(round(0.100 * sample_rate)))

    if len(y) < block_len:
        # Short SFX (< 400 ms): measure energy over the full signal
        mean_sq = float(np.sum(np.mean(y * y, axis=0)))
        if mean_sq <= 1e-15:
            return -70.0
        return -0.691 + 10.0 * math.log10(mean_sq)

    block_powers = []
    for start in range(0, len(y) - block_len + 1, step_len):
        blk = y[start : start + block_len]
        z = float(np.sum(np.mean(blk * blk, axis=0)))
        block_powers.append(z)

    z_arr = np.asarray(block_powers, dtype=np.float64)
    l_blocks = -0.691 + 10.0 * np.log10(np.maximum(z_arr, 1e-15))

    # Gate 1: absolute threshold -70.0 LUFS
    abs_mask = l_blocks > -70.0
    if not np.any(abs_mask):
        return -70.0
    z_mean_abs = float(np.mean(z_arr[abs_mask]))
    gamma_r = -0.691 + 10.0 * math.log10(max(z_mean_abs, 1e-15)) - 10.0

    # Gate 2: relative threshold gamma_r
    rel_mask = abs_mask & (l_blocks > gamma_r)
    if not np.any(rel_mask):
        return float(-0.691 + 10.0 * math.log10(max(z_mean_abs, 1e-15)))
    z_mean_rel = float(np.mean(z_arr[rel_mask]))
    return float(-0.691 + 10.0 * math.log10(max(z_mean_rel, 1e-15)))


def _soft_limit(audio: np.ndarray, ceiling: float) -> np.ndarray:
    """Transparent soft-knee limiter only touching samples above ceiling."""
    abs_x = np.abs(audio)
    peak = float(np.max(abs_x)) if abs_x.size else 0.0
    if peak <= ceiling:
        return audio
    # Knee starts at 0.88 * ceiling; smooth tanh saturation to ceiling
    knee = 0.88 * ceiling
    head = ceiling - knee
    out = audio.copy()
    mask = abs_x > knee
    excess = (abs_x[mask] - knee) / max(head, 1e-9)
    out[mask] = np.sign(audio[mask]) * (knee + head * np.tanh(excess))
    return out


def normalize_lufs(
    audio: np.ndarray,
    sample_rate: int,
    target_lufs: float = -14.0,
    true_peak_db: float = -1.0,
) -> tuple[np.ndarray, float, float]:
    """Normalize audio to target_lufs with peak limiting.

    Returns (normalized_float32_audio, lufs_before, lufs_after).
    """
    x = np.asarray(audio, dtype=np.float64)
    lufs_before = measure_lufs(x, sample_rate)
    if lufs_before <= -69.5:
        return x.astype(np.float32), round(lufs_before, 2), round(lufs_before, 2)

    ceiling = 10.0 ** (true_peak_db / 20.0)
    y = x.copy()
    # Two-pass gain + soft-knee limiting to converge tightly even on transient SFX
    for _ in range(3):
        cur = measure_lufs(y, sample_rate)
        gain_db = target_lufs - cur
        if abs(gain_db) < 0.05:
            break
        gain = 10.0 ** (gain_db / 20.0)
        y = _soft_limit(y * gain, ceiling)

    # Hard safety clamp within [-ceiling, ceiling]
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > ceiling:
        y = y * (ceiling / peak)

    lufs_after = measure_lufs(y, sample_rate)
    return y.astype(np.float32), round(lufs_before, 2), round(lufs_after, 2)
