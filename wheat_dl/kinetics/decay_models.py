
from typing import Dict, List, Optional, Tuple
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

warnings.filterwarnings("ignore", category=RuntimeWarning)


def model_linear(t: np.ndarray, a: float, b: float) -> np.ndarray:
    """Linear decay baseline I(t) = a * t + b."""
    return a * t + b


def model_single_exp(t: np.ndarray, a: float, tau: float, c: float) -> np.ndarray:
    """Single-exponential decay model."""
    return c + a * np.exp(-t / tau)


def model_double_exp(
    t: np.ndarray, a1: float, tau1: float, a2: float, dtau: float, c: float
) -> np.ndarray:
    """Double-exponential decay model parameterized with positive tau gap."""
    return c + a1 * np.exp(-t / tau1) + a2 * np.exp(-t / (tau1 + dtau))


def model_stretched_exp(t: np.ndarray, a: float, tau: float, beta: float, c: float) -> np.ndarray:
    """Stretched-exponential (Kohlrausch) decay model."""
    return c + a * np.exp(-np.power(np.maximum(t, 0.0) / tau, beta))


def model_hyperbolic(t: np.ndarray, a: float, tau: float, beta: float, c: float) -> np.ndarray:
    """Hyperbolic (Becquerel) decay model."""
    return c + a / np.power(1.0 + np.maximum(t, 0.0) / tau, beta)


def compute_fit_goodness(
    x: np.ndarray, pred: np.ndarray, k_params: int
) -> Tuple[float, float, float, float]:
    """Compute RMSE, R-squared, AIC, and BIC using identical residual definitions."""
    n = len(x)
    resid = x - pred
    rss = float(np.sum(resid ** 2))
    tss = float(np.sum((x - np.mean(x)) ** 2))
    rmse = float(np.sqrt(rss / n))
    r2 = float(1.0 - rss / tss) if tss > 0 else float("nan")
    rss_safe = max(rss, 1e-12)
    aic = float(n * np.log(rss_safe / n) + 2.0 * k_params)
    bic = float(n * np.log(rss_safe / n) + k_params * np.log(n))
    return rmse, r2, aic, bic


def fit_all_decay_models_single(x: np.ndarray, dt: float = 0.1) -> Dict[str, object]:
    """Fit all five decay models to a single DL curve under A > 0, C >= 0 constraints."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    t = np.arange(n, dtype=np.float64) * dt
    scale = max(float(np.max(np.abs(arr))), 1.0)
    z = arr / scale
    c_hi = max(float(np.percentile(z[-max(4, n // 5) :], 75)), 1e-3)
    c0 = min(max(0.0, float(np.median(z[-max(4, n // 5) :])) * 0.5), c_hi * 0.9)
    a0 = max(float(np.mean(z[:3]) - c0), 1e-3)
    lo_tau = dt / 20.0
    hi_tau = max(t[-1] * 20.0, dt)

    rec: Dict[str, object] = {}

    a_lin, b_lin = np.polyfit(t, arr, 1)
    pred_lin = model_linear(t, a_lin, b_lin)
    rmse, r2, aic, bic = compute_fit_goodness(arr, pred_lin, k_params=2)
    rec.update(
        lin_ok=True, lin_a=float(a_lin), lin_b=float(b_lin),
        lin_rmse=rmse, lin_r2=r2, lin_aic=aic, lin_bic=bic,
    )

    try:
        p, _ = curve_fit(
            model_single_exp, t, z,
            p0=[a0, max(t[-1] * 0.25, dt), c0],
            bounds=([1e-5, lo_tau, 0.0], [10.0, hi_tau, c_hi]),
            maxfev=3000,
        )
        pred = model_single_exp(t, *p) * scale
        rmse, r2, aic, bic = compute_fit_goodness(arr, pred, k_params=3)
        rec.update(
            exp1_ok=True, exp1_A=float(p[0] * scale), exp1_tau=float(p[1]),
            exp1_C=float(p[2] * scale), exp1_rmse=rmse, exp1_r2=r2,
            exp1_aic=aic, exp1_bic=bic,
        )
    except Exception:
        rec.update(
            exp1_ok=False, exp1_A=np.nan, exp1_tau=np.nan, exp1_C=np.nan,
            exp1_rmse=np.nan, exp1_r2=np.nan, exp1_aic=np.nan, exp1_bic=np.nan,
        )

    try:
        p, _ = curve_fit(
            model_double_exp, t, z,
            p0=[a0 * 0.55, max(t[-1] * 0.06, dt), a0 * 0.45, max(t[-1] * 0.4, dt), c0],
            bounds=([1e-5, lo_tau, 1e-5, dt * 0.5, 0.0], [10.0, t[-1] * 5.0, 10.0, hi_tau, c_hi]),
            maxfev=4000,
        )
        pred = model_double_exp(t, *p) * scale
        rmse, r2, aic, bic = compute_fit_goodness(arr, pred, k_params=5)
        rec.update(
            exp2_ok=True, exp2_A1=float(p[0] * scale), exp2_tau1=float(p[1]),
            exp2_A2=float(p[2] * scale), exp2_tau2=float(p[1] + p[3]),
            exp2_C=float(p[4] * scale), exp2_rmse=rmse, exp2_r2=r2,
            exp2_aic=aic, exp2_bic=bic,
        )
    except Exception:
        rec.update(
            exp2_ok=False, exp2_A1=np.nan, exp2_tau1=np.nan, exp2_A2=np.nan,
            exp2_tau2=np.nan, exp2_C=np.nan, exp2_rmse=np.nan, exp2_r2=np.nan,
            exp2_aic=np.nan, exp2_bic=np.nan,
        )

    try:
        p, _ = curve_fit(
            model_stretched_exp, t, z,
            p0=[a0, max(t[-1] * 0.2, dt), 0.6, c0],
            bounds=([1e-5, lo_tau, 0.05, 0.0], [10.0, hi_tau, 3.0, c_hi]),
            maxfev=4000,
        )
        pred = model_stretched_exp(t, *p) * scale
        rmse, r2, aic, bic = compute_fit_goodness(arr, pred, k_params=4)
        rec.update(
            se_ok=True, se_A=float(p[0] * scale), se_tau=float(p[1]),
            se_beta=float(p[2]), se_C=float(p[3] * scale),
            se_rmse=rmse, se_r2=r2, se_aic=aic, se_bic=bic,
        )
    except Exception:
        rec.update(
            se_ok=False, se_A=np.nan, se_tau=np.nan, se_beta=np.nan, se_C=np.nan,
            se_rmse=np.nan, se_r2=np.nan, se_aic=np.nan, se_bic=np.nan,
        )

    try:
        p, _ = curve_fit(
            model_hyperbolic, t, z,
            p0=[a0, max(t[-1] / 5.0, dt), 0.5, c0],
            bounds=([1e-5, lo_tau, 0.05, 0.0], [10.0, hi_tau, 10.0, c_hi]),
            maxfev=5000,
        )
        a_val = float(p[0] * scale)
        tau_val = float(p[1])
        beta_val = float(p[2])
        c_val = float(p[3] * scale)
        pred = model_hyperbolic(t, *p) * scale
        rmse, r2, aic, bic = compute_fit_goodness(arr, pred, k_params=4)
        near = bool(
            tau_val <= lo_tau * 1.01
            or tau_val >= hi_tau * 0.99
            or p[0] <= 1e-5
            or beta_val <= 0.0505
            or beta_val >= 9.9
        )
        rec.update(
            hyp_ok=True, hyp_near_bound=near,
            hyp_A=a_val, hyp_tau=tau_val, hyp_beta=beta_val, hyp_C=c_val,
            hyp_rmse=rmse, hyp_r2=r2, hyp_aic=aic, hyp_bic=bic,
        )
    except Exception:
        rec.update(
            hyp_ok=False, hyp_near_bound=False,
            hyp_A=np.nan, hyp_tau=np.nan, hyp_beta=np.nan, hyp_C=np.nan,
            hyp_rmse=np.nan, hyp_r2=np.nan, hyp_aic=np.nan, hyp_bic=np.nan,
        )

    return rec


def fit_all_curves(
    sequences: np.ndarray,
    dt: float = 0.1,
    labels: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Fit all five decay models across a batch of DL trajectories."""
    records: List[Dict[str, object]] = []
    for idx, curve in enumerate(sequences):
        rec = fit_all_decay_models_single(curve, dt=dt)
        rec["row"] = int(idx)
        if labels is not None:
            rec["cultivar"] = str(labels[idx])
        records.append(rec)
    return pd.DataFrame(records)


def summarize_model_comparison(df_fit: pd.DataFrame) -> pd.DataFrame:
    """Aggregate R-squared, RMSE, AIC, BIC, and best-model counts for all five models."""
    specs = [
        ("Linear", "lin", 2),
        ("Single exponential", "exp1", 3),
        ("Double exponential", "exp2", 5),
        ("Stretched exponential (Kohlrausch)", "se", 4),
        ("Hyperbolic (Becquerel)", "hyp", 4),
    ]
    rows: List[Dict[str, object]] = []
    for name, pfx, k_params in specs:
        ok = df_fit[f"{pfx}_ok"].astype(bool)
        sub = df_fit[ok]
        rows.append(
            dict(
                model=name,
                n_params=k_params,
                converged_n=int(ok.sum()),
                converged_pct=float(ok.mean() * 100.0),
                r2_mean=float(sub[f"{pfx}_r2"].mean()),
                r2_sd=float(sub[f"{pfx}_r2"].std(ddof=1)) if len(sub) > 1 else 0.0,
                r2_median=float(sub[f"{pfx}_r2"].median()),
                rmse_mean=float(sub[f"{pfx}_rmse"].mean()),
                rmse_sd=float(sub[f"{pfx}_rmse"].std(ddof=1)) if len(sub) > 1 else 0.0,
                aic_mean=float(sub[f"{pfx}_aic"].mean()),
                aic_median=float(sub[f"{pfx}_aic"].median()),
                bic_mean=float(sub[f"{pfx}_bic"].mean()),
                bic_median=float(sub[f"{pfx}_bic"].median()),
            )
        )

    aic_mat = np.column_stack([df_fit[f"{p}_aic"].fillna(np.inf).to_numpy() for _, p, _ in specs])
    bic_mat = np.column_stack([df_fit[f"{p}_bic"].fillna(np.inf).to_numpy() for _, p, _ in specs])
    aic_best = np.argmin(aic_mat, axis=1)
    bic_best = np.argmin(bic_mat, axis=1)
    for idx, row in enumerate(rows):
        row["aic_best_count"] = int(np.sum(aic_best == idx))
        row["aic_best_pct"] = float(np.mean(aic_best == idx) * 100.0)
        row["bic_best_count"] = int(np.sum(bic_best == idx))
        row["bic_best_pct"] = float(np.mean(bic_best == idx) * 100.0)

    return pd.DataFrame(rows)
