"""
Strictly optional, disabled-by-default experimental optical green-channel rPPG helper.

Controlled exclusively by `settings.VISION_ALLOW_REMOTE_RPPG_EXPERIMENTAL`.
Always reports signal-to-noise ratio (SNR) and lighting/FPS/motion caveats,
and never replaces HW-227 pulse hardware or derives SpO2 / BP / temperature.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

from backend.app.config import settings
from backend.app.vision.schemas import ExperimentalRPPGResult


def estimate_experimental_rppg(
    green_means: Sequence[Tuple[float, float]]
) -> ExperimentalRPPGResult:
    """
    `green_means`: sequence of `(timestamp_s, mean_green_intensity)` forehead ROI samples.
    Requires `VISION_ALLOW_REMOTE_RPPG_EXPERIMENTAL=true` and >= 90 uniform samples (~6+ sec).
    """
    if not settings.VISION_ALLOW_REMOTE_RPPG_EXPERIMENTAL:
        return ExperimentalRPPGResult(
            enabled=False,
            status="disabled_by_default",
            window_frames=len(green_means),
        )

    if len(green_means) < 90:
        return ExperimentalRPPGResult(
            enabled=True,
            status="insufficient_samples",
            window_frames=len(green_means),
        )

    ts = np.array([t for t, _ in green_means], dtype=np.float64)
    sig = np.array([g for _, g in green_means], dtype=np.float64)
    dt = np.diff(ts)
    mean_dt = float(np.mean(dt))
    if mean_dt <= 0.0:
        return ExperimentalRPPGResult(enabled=True, status="invalid_timestamps", window_frames=len(green_means))

    fs = 1.0 / mean_dt
    if fs < 10.0:
        return ExperimentalRPPGResult(
            enabled=True,
            status="fps_too_low_for_rppg",
            window_frames=len(green_means),
        )

    sig = sig - np.mean(sig)
    std = float(np.std(sig))
    if std < 1e-4:
        return ExperimentalRPPGResult(enabled=True, status="flat_signal", window_frames=len(green_means))

    sig = sig / std
    freqs = np.fft.rfftfreq(len(sig), d=mean_dt)
    spectrum = np.abs(np.fft.rfft(sig)) ** 2
    band = (freqs >= 0.75) & (freqs <= 3.0)  # 45 to 180 BPM
    if not np.any(band):
        return ExperimentalRPPGResult(enabled=True, status="no_cardiac_band", window_frames=len(green_means))

    band_freqs = freqs[band]
    band_power = spectrum[band]
    peak_idx = int(np.argmax(band_power))
    peak_freq = float(band_freqs[peak_idx])
    peak_val = float(band_power[peak_idx])
    noise_floor = float(np.mean(np.delete(band_power, peak_idx))) if len(band_power) > 1 else 1e-6
    snr_db = round(10.0 * float(np.log10(max(peak_val, 1e-9) / max(noise_floor, 1e-9))), 2)

    if snr_db < 3.0:
        return ExperimentalRPPGResult(
            enabled=True,
            status="low_snr_rejected",
            snr_db=snr_db,
            window_frames=len(green_means),
        )

    return ExperimentalRPPGResult(
        enabled=True,
        status="experimental_estimate",
        estimated_bpm=round(peak_freq * 60.0, 1),
        snr_db=snr_db,
        window_frames=len(green_means),
    )
