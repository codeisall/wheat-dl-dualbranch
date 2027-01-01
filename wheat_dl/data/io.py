
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

DISPLAY_NAME_MAP = {
    "jinmaiDL": "Jinmai",
    "yunhanDL": "Yunhan",
    "zheng129DL": "Zhengmai 129",
    "zheng136DL": "Zhengmai 136",
    "jinmai": "Jinmai",
    "yunhan": "Yunhan",
    "zhengmai 129": "Zhengmai 129",
    "zhengmai 136": "Zhengmai 136",
}


def standardize_cultivar_name(raw_label: str) -> str:
    """Map raw cultivar identifiers to standardized display names."""
    key = str(raw_label).strip()
    if key in DISPLAY_NAME_MAP:
        return DISPLAY_NAME_MAP[key]
    low = key.lower()
    return DISPLAY_NAME_MAP.get(low, key)


def _extract_signals(df: pd.DataFrame, points: int, drop_cols: Sequence[str]) -> np.ndarray:
    drop_set = set(drop_cols)
    cols = [c for c in df.columns if c not in drop_set]
    if len(cols) != points:
        raise ValueError(f"Expected {points} signal columns, found {len(cols)}.")
    signals = df[cols].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
    if not np.isfinite(signals).all():
        raise ValueError("Non-finite values detected in delayed luminescence trajectories.")
    return signals


def load_trajectories(
    path: str | Path,
    label_col: str = "class",
    points: int = 200,
    exclude_cols: Optional[Sequence[str]] = None,
    require_labels: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Load DL trajectories and optional labels from XLSX or CSV.

    Returns:
        Tuple of (signals [n, points], raw_labels [n] or None, display_labels [n] or None).
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Input data file not found: {file_path}")

    excl: List[str] = list(exclude_cols) if exclude_cols else []
    suffix = file_path.suffix.lower()

    if suffix == ".csv":
        df = pd.read_csv(file_path)
        has_label = label_col in df.columns
        if require_labels and not has_label:
            raise ValueError(f"Missing required label column '{label_col}' in {file_path}.")
        if has_label:
            if df[label_col].isna().any():
                raise ValueError(f"NaN values found in label column '{label_col}'.")
            raw_labels = df[label_col].astype(str).to_numpy()
            display_labels = np.array([standardize_cultivar_name(v) for v in raw_labels], dtype=object)
            signals = _extract_signals(df, points, excl + [label_col])
            return signals, raw_labels, display_labels
        signals = _extract_signals(df, points, excl)
        return signals, None, None

    if suffix in (".xlsx", ".xls"):
        excel = pd.ExcelFile(file_path, engine="openpyxl" if suffix == ".xlsx" else None)
        sheet_names = excel.sheet_names

        if len(sheet_names) == 1:
            df = pd.read_excel(excel, sheet_name=sheet_names[0])
            has_label = label_col in df.columns
            if require_labels and not has_label:
                raise ValueError(f"Missing required label column '{label_col}' in {file_path}.")
            if has_label:
                if df[label_col].isna().any():
                    raise ValueError(f"NaN values found in label column '{label_col}'.")
                raw_labels = df[label_col].astype(str).to_numpy()
                display_labels = np.array([standardize_cultivar_name(v) for v in raw_labels], dtype=object)
                signals = _extract_signals(df, points, excl + [label_col])
                return signals, raw_labels, display_labels
            signals = _extract_signals(df, points, excl)
            return signals, None, None

        sig_parts: List[np.ndarray] = []
        lbl_parts: List[np.ndarray] = []
        for sheet in sheet_names:
            df_sheet = pd.read_excel(excel, sheet_name=sheet)
            if df_sheet.empty:
                continue
            if label_col in df_sheet.columns and not df_sheet[label_col].isna().any():
                lbl = df_sheet[label_col].astype(str).to_numpy()
                sig = _extract_signals(df_sheet, points, excl + [label_col])
            else:
                lbl = np.full(len(df_sheet), str(sheet), dtype=object)
                sig = _extract_signals(df_sheet, points, excl)
            sig_parts.append(sig)
            lbl_parts.append(lbl)

        if not sig_parts:
            raise ValueError(f"No non-empty sheets found in {file_path}.")
        signals = np.vstack(sig_parts)
        raw_labels = np.concatenate(lbl_parts)
        display_labels = np.array([standardize_cultivar_name(v) for v in raw_labels], dtype=object)
        return signals, raw_labels, display_labels

    raise ValueError(f"Unsupported file format '{suffix}'. Use .xlsx, .xls, or .csv.")
