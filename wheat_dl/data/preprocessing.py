
import pickle
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from sklearn.preprocessing import PowerTransformer, StandardScaler


class LeakageFreePreprocessor:
    """Fit all scalers, imputers, and power transforms strictly on training folds."""

    def __init__(self, clip_value: float = 6.0) -> None:
        self.clip_value = float(clip_value)
        self.seq_scaler_: Optional[StandardScaler] = None
        self.log_mean_: float = 0.0
        self.log_std_: float = 1.0
        self.phy_medians_: Optional[np.ndarray] = None
        self.phy_transformer_: Optional[object] = None
        self.is_fitted_: bool = False

    def fit(self, sequences: np.ndarray, descriptors: np.ndarray) -> "LeakageFreePreprocessor":
        """Fit sequence and descriptor transforms using training data only."""
        xs = np.asarray(sequences, dtype=np.float64)
        xp = np.asarray(descriptors, dtype=np.float64)

        self.seq_scaler_ = StandardScaler().fit(xs)
        log_xs = np.log1p(np.maximum(xs, 0.0))
        self.log_mean_ = float(log_xs.mean())
        self.log_std_ = float(log_xs.std()) + 1e-6

        clean = np.where(np.isfinite(xp), xp, np.nan)
        med = np.zeros(clean.shape[1], dtype=np.float64)
        for j in range(clean.shape[1]):
            valid = clean[:, j][np.isfinite(clean[:, j])]
            if len(valid) > 0:
                med[j] = float(np.median(valid))
        self.phy_medians_ = med
        clean = np.where(np.isfinite(clean), clean, med[None, :])

        try:
            pt = PowerTransformer(method="yeo-johnson", standardize=True)
            pt.fit(clean)
            transformed = pt.transform(clean)
            if not np.isfinite(transformed).all():
                raise ValueError("Non-finite PowerTransformer output.")
            self.phy_transformer_ = pt
        except Exception:
            self.phy_transformer_ = StandardScaler().fit(clean)

        self.is_fitted_ = True
        return self

    def transform(self, sequences: np.ndarray, descriptors: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Transform raw trajectories and descriptors into normalized tensors."""
        if not self.is_fitted_:
            raise RuntimeError("LeakageFreePreprocessor must be fitted before calling transform.")

        xs = np.asarray(sequences, dtype=np.float64)
        xp = np.asarray(descriptors, dtype=np.float64)

        ch0 = self.seq_scaler_.transform(xs)
        log_xs = np.log1p(np.maximum(xs, 0.0))
        ch1 = (log_xs - self.log_mean_) / self.log_std_
        row_mean = xs.mean(axis=1, keepdims=True)
        row_std = xs.std(axis=1, keepdims=True) + 1e-6
        ch2 = (xs - row_mean) / row_std
        seq_arr = np.stack([ch0, ch1, ch2], axis=1)

        clean = np.where(np.isfinite(xp), xp, np.nan)
        clean = np.where(np.isfinite(clean), clean, self.phy_medians_[None, :])
        phy_arr = self.phy_transformer_.transform(clean)

        seq_arr = np.clip(seq_arr, -self.clip_value, self.clip_value).astype(np.float32)
        phy_arr = np.clip(phy_arr, -self.clip_value, self.clip_value).astype(np.float32)
        return seq_arr, phy_arr

    def fit_transform(self, sequences: np.ndarray, descriptors: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Fit on training arrays and immediately return transformed arrays."""
        return self.fit(sequences, descriptors).transform(sequences, descriptors)

    def save(self, path: str | Path) -> None:
        """Serialize fitted preprocessor state to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as handle:
            pickle.dump(self, handle)

    @classmethod
    def load(cls, path: str | Path) -> "LeakageFreePreprocessor":
        """Load a previously saved preprocessor from disk."""
        with Path(path).open("rb") as handle:
            obj = pickle.load(handle)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected LeakageFreePreprocessor, got {type(obj).__name__}.")
        return obj
