

from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

from wheat_dl.kinetics.decay_models import fit_all_curves

DESCRIPTOR_NAMES = [
    "mean",
    "std",
    "max",
    "min",
    "skew",
    "kurtosis",
    "slope_cps_s",
    "decay_ratio",
    "VMR",
    "diff_std",
    "FFT_energy",
    "FFT_centroid_Hz",
    "early_mean_0_4s",
    "mid_mean_4_8s",
    "late_mean_8_20s",
    "decay_ratio_early_mid",
    "early_log_decay_rate",
    "t50_s",
    "hyp_logA",
    "hyp_logTau",
    "hyp_beta",
    "hyp_C",
]


def extract_descriptors(
    sequences: np.ndarray,
    dt: float = 0.1,
    df_fit: Optional[pd.DataFrame] = None,
) -> np.ndarray:
    """Compute the 22-D kinetic and statistical descriptor matrix [n, 22]."""
    xs = np.asarray(sequences, dtype=np.float64)
    if df_fit is None:
        df_fit = fit_all_curves(xs, dt=dt)

    n = xs.shape[1]
    t = np.arange(n, dtype=np.float64) * dt
    freqs = np.fft.rfftfreq(n, d=dt)[1:]
    idx_e = max(4, int(round(4.0 / dt)))
    idx_m = max(idx_e + 4, int(round(8.0 / dt)))

    rows_18 = []
    for x in xs:
        m = float(np.mean(x))
        s = float(np.std(x))
        early_3 = float(np.mean(x[: n // 3]))
        late_3 = float(np.mean(x[-n // 3 :]))
        slope_cps_s = float(np.polyfit(t, x, 1)[0])
        decay_ratio = float((early_3 - late_3) / (early_3 + 1e-6))
        vmr = float((s * s) / (m + 1e-6))
        diff_std = float(np.std(np.diff(x)))

        fft_amp = np.abs(np.fft.rfft(x - m))[1:]
        fft_energy = float(np.sum(fft_amp ** 2))
        fft_centroid_hz = float(np.sum(freqs * fft_amp) / (np.sum(fft_amp) + 1e-6))

        early_m = float(np.mean(x[:idx_e]))
        mid_m = float(np.mean(x[idx_e:idx_m]))
        late_m = float(np.mean(x[idx_m:]))
        dr_em = float((early_m - mid_m) / (early_m + 1e-6))
        log_early = np.log1p(np.maximum(x[:idx_e], 0.0))
        early_log_rate = float(np.polyfit(t[:idx_e], log_early, 1)[0])

        base_floor = float(np.percentile(x[idx_m:], 10))
        excess = np.maximum(x - base_floor, 0.0)
        csum = np.cumsum(excess)
        if csum[-1] > 1e-6:
            t50_idx = int(np.searchsorted(csum, 0.5 * csum[-1]))
            t50_s = float(t[min(t50_idx, n - 1)])
        else:
            t50_s = float(t[n // 2])

        rows_18.append([
            m, s, float(np.max(x)), float(np.min(x)),
            float(skew(x)), float(kurtosis(x)),
            slope_cps_s, decay_ratio, vmr, diff_std,
            fft_energy, fft_centroid_hz,
            early_m, mid_m, late_m, dr_em, early_log_rate, t50_s,
        ])

    x18 = np.asarray(rows_18, dtype=np.float64)
    hyp_a = df_fit["hyp_A"].to_numpy(dtype=np.float64)
    hyp_tau = df_fit["hyp_tau"].to_numpy(dtype=np.float64)
    hyp_beta = df_fit["hyp_beta"].to_numpy(dtype=np.float64)
    hyp_c = df_fit["hyp_C"].to_numpy(dtype=np.float64)

    hyp4 = np.column_stack([
        np.where(np.isfinite(hyp_a), np.log(np.maximum(hyp_a, 1e-6)), np.nan),
        np.where(np.isfinite(hyp_tau), np.log(np.maximum(hyp_tau, 1e-6)), np.nan),
        hyp_beta,
        hyp_c,
    ])
    return np.column_stack([x18, hyp4])
