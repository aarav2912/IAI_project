"""
Data Preprocessing & Feature Engineering Pipeline
===================================================
Handles:
  - Normalization (per-event z-score + global min-max)
  - Sequence windowing for LSTM / Transformer
  - Train/Val/Test splits (no data leakage — chronological)
  - Feature groups for selective input ablations
"""

import numpy as np
import pandas as pd
import os
import json
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
import joblib


# ─────────────────────────────────────────────
#  Feature Groups
# ─────────────────────────────────────────────
FEATURE_GROUPS = {
    "price":      ["open", "high", "low", "close", "volume"],
    "returns":    ["daily_return"],
    "technical":  ["ma20", "ma50", "ma200", "rolling_vol_20d",
                   "rsi_14", "macd", "macd_signal", "macd_hist"],
    "macro":      ["bond_yield_10y", "gold_price", "oil_price", "vix"],
    "war":        ["war_intensity", "regime_signal",
                   "geopolitical_risk_index", "news_sentiment",
                   "economic_uncertainty"],
}

ALL_FEATURES = (
    FEATURE_GROUPS["price"]
    + FEATURE_GROUPS["returns"]
    + FEATURE_GROUPS["technical"]
    + FEATURE_GROUPS["macro"]
    + FEATURE_GROUPS["war"]
)

TARGET_REG = "next_day_return"      # regression target
TARGET_CLS = "direction"            # classification target


class CrisisDataPreprocessor:
    """
    Full preprocessing pipeline for war/crisis market datasets.

    Parameters
    ----------
    seq_len : int
        Look-back window length for LSTM / Transformer.
    pred_horizon : int
        How many steps ahead to predict (default = 1).
    feature_set : str
        One of 'all', 'price_only', 'price_technical', 'price_war'.
    scale_method : str
        'standard' (z-score) or 'minmax'.
    """

    def __init__(
        self,
        seq_len: int = 60,
        pred_horizon: int = 1,
        feature_set: str = "all",
        scale_method: str = "standard",
    ):
        self.seq_len = seq_len
        self.pred_horizon = pred_horizon
        self.feature_set = feature_set
        self.scale_method = scale_method
        self.scaler = None
        self.feature_cols = None
        self.fitted = False

    def _select_features(self) -> list:
        if self.feature_set == "all":
            return ALL_FEATURES
        elif self.feature_set == "price_only":
            return FEATURE_GROUPS["price"] + FEATURE_GROUPS["returns"]
        elif self.feature_set == "price_technical":
            return (FEATURE_GROUPS["price"] + FEATURE_GROUPS["returns"]
                    + FEATURE_GROUPS["technical"])
        elif self.feature_set == "price_war":
            return (FEATURE_GROUPS["price"] + FEATURE_GROUPS["returns"]
                    + FEATURE_GROUPS["macro"] + FEATURE_GROUPS["war"])
        else:
            raise ValueError(f"Unknown feature_set: {self.feature_set}")

    def _build_scaler(self):
        if self.scale_method == "standard":
            return StandardScaler()
        elif self.scale_method == "minmax":
            return MinMaxScaler(feature_range=(-1, 1))
        else:
            raise ValueError(f"Unknown scale_method: {self.scale_method}")

    def fit(self, df: pd.DataFrame) -> "CrisisDataPreprocessor":
        self.feature_cols = self._select_features()
        # Verify columns exist
        missing = [c for c in self.feature_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns in DataFrame: {missing}")

        X = df[self.feature_cols].values
        self.scaler = self._build_scaler()
        self.scaler.fit(X)
        self.fitted = True
        return self

    def transform_sequences(
        self, df: pd.DataFrame
    ):
        """
        Returns
        -------
        X : np.ndarray  shape (N, seq_len, n_features)
        y_reg : np.ndarray  shape (N,)
        y_cls : np.ndarray  shape (N,)
        meta : pd.DataFrame  index aligned to X
        """
        if not self.fitted:
            raise RuntimeError("Call fit() before transform_sequences().")

        X_raw = self.scaler.transform(df[self.feature_cols].values)
        y_reg = df[TARGET_REG].values
        y_cls = df[TARGET_CLS].values

        n = len(X_raw) - self.seq_len - self.pred_horizon + 1
        if n <= 0:
            raise ValueError(
                f"Not enough rows ({len(X_raw)}) for seq_len={self.seq_len}"
            )

        X_seq = np.stack([
            X_raw[i: i + self.seq_len]
            for i in range(n)
        ])  # (N, seq_len, n_features)

        y_reg_out = y_reg[self.seq_len + self.pred_horizon - 1:]
        y_cls_out = y_cls[self.seq_len + self.pred_horizon - 1:]

        meta_idx = df.index[self.seq_len + self.pred_horizon - 1:]
        meta = df.loc[meta_idx, ["event", "market_regime", "region"]].copy()

        return X_seq, y_reg_out, y_cls_out, meta

    def fit_transform(self, df: pd.DataFrame):
        self.fit(df)
        return self.transform_sequences(df)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        joblib.dump({
            "scaler": self.scaler,
            "feature_cols": self.feature_cols,
            "seq_len": self.seq_len,
            "pred_horizon": self.pred_horizon,
            "feature_set": self.feature_set,
            "scale_method": self.scale_method,
        }, path)
        print(f"Preprocessor saved → {path}")

    @classmethod
    def load(cls, path: str) -> "CrisisDataPreprocessor":
        d = joblib.load(path)
        obj = cls(
            seq_len=d["seq_len"],
            pred_horizon=d["pred_horizon"],
            feature_set=d["feature_set"],
            scale_method=d["scale_method"],
        )
        obj.scaler = d["scaler"]
        obj.feature_cols = d["feature_cols"]
        obj.fitted = True
        return obj


def chronological_split(
    X: np.ndarray,
    y_reg: np.ndarray,
    y_cls: np.ndarray,
    meta: pd.DataFrame,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
):
    """
    Strict chronological split — no shuffling to prevent data leakage.
    """
    n = len(X)
    test_cut  = int(n * (1 - test_ratio))
    val_cut   = int(n * (1 - test_ratio - val_ratio))

    def _split(arr):
        return arr[:val_cut], arr[val_cut:test_cut], arr[test_cut:]

    X_tr, X_val, X_te = _split(X)
    yr_tr, yr_val, yr_te = _split(y_reg)
    yc_tr, yc_val, yc_te = _split(y_cls)
    m_tr, m_val, m_te = (
        meta.iloc[:val_cut],
        meta.iloc[val_cut:test_cut],
        meta.iloc[test_cut:],
    )

    return (
        (X_tr,  yr_tr,  yc_tr,  m_tr),
        (X_val, yr_val, yc_val, m_val),
        (X_te,  yr_te,  yc_te,  m_te),
    )


def load_and_prepare(
    data_dir: str = "data/raw",
    seq_len: int = 60,
    feature_set: str = "all",
    scale_method: str = "standard",
    preprocessor_save_path: str = "data/processed/preprocessor.pkl",
    verbose: bool = True,
):
    """
    End-to-end: load combined CSV → preprocess → split → return numpy arrays.
    """
    combined_path = os.path.join(data_dir, "COMBINED_ALL_CRISES.csv")
    if not os.path.exists(combined_path):
        raise FileNotFoundError(
            f"Run data/generate_datasets.py first. Expected: {combined_path}"
        )

    df = pd.read_csv(combined_path, index_col="date", parse_dates=True)

    # Drop NaN rows
    df = df[ALL_FEATURES + [TARGET_REG, TARGET_CLS, "event", "market_regime", "region"]]
    df = df.dropna()

    if verbose:
        print(f"Loaded combined dataset: {df.shape}")
        print(f"Events: {df['event'].nunique()} | Rows: {len(df)}")

    # Fit preprocessor on training portion (first 80%)
    train_end = int(len(df) * 0.80)
    df_train_fit = df.iloc[:train_end]

    preprocessor = CrisisDataPreprocessor(
        seq_len=seq_len,
        feature_set=feature_set,
        scale_method=scale_method,
    )
    preprocessor.fit(df_train_fit)

    # Transform full dataset into sequences
    X, y_reg, y_cls, meta = preprocessor.transform_sequences(df)

    if verbose:
        print(f"Sequences generated: X={X.shape}, y_reg={y_reg.shape}")

    # Chronological split
    train_data, val_data, test_data = chronological_split(X, y_reg, y_cls, meta)
    X_tr, yr_tr, yc_tr, m_tr = train_data
    X_val, yr_val, yc_val, m_val = val_data
    X_te, yr_te, yc_te, m_te = test_data

    if verbose:
        print(f"Train: {X_tr.shape} | Val: {X_val.shape} | Test: {X_te.shape}")

    # Save preprocessor
    os.makedirs(os.path.dirname(preprocessor_save_path), exist_ok=True)
    preprocessor.save(preprocessor_save_path)

    # Save processed arrays
    processed_dir = os.path.dirname(preprocessor_save_path)
    np.save(os.path.join(processed_dir, "X_train.npy"), X_tr)
    np.save(os.path.join(processed_dir, "X_val.npy"),   X_val)
    np.save(os.path.join(processed_dir, "X_test.npy"),  X_te)
    np.save(os.path.join(processed_dir, "y_reg_train.npy"), yr_tr)
    np.save(os.path.join(processed_dir, "y_reg_val.npy"),   yr_val)
    np.save(os.path.join(processed_dir, "y_reg_test.npy"),  yr_te)
    np.save(os.path.join(processed_dir, "y_cls_train.npy"), yc_tr)
    np.save(os.path.join(processed_dir, "y_cls_val.npy"),   yc_val)
    np.save(os.path.join(processed_dir, "y_cls_test.npy"),  yc_te)
    m_tr.to_csv(os.path.join(processed_dir, "meta_train.csv"))
    m_val.to_csv(os.path.join(processed_dir, "meta_val.csv"))
    m_te.to_csv(os.path.join(processed_dir, "meta_test.csv"))

    if verbose:
        print(f"Processed data saved → {processed_dir}/")

    return {
        "train": train_data,
        "val":   val_data,
        "test":  test_data,
        "preprocessor": preprocessor,
        "feature_cols": preprocessor.feature_cols,
        "n_features": len(preprocessor.feature_cols),
        "seq_len": seq_len,
    }


if __name__ == "__main__":
    # Quick sanity check
    from data.generate_datasets import generate_all_datasets
    print("Generating datasets...")
    generate_all_datasets()
    print("\nPreprocessing...")
    result = load_and_prepare()
    X_tr, yr_tr, yc_tr, _ = result["train"]
    print(f"\n✓ X_train: {X_tr.shape}")
    print(f"✓ y_reg sample (first 5): {yr_tr[:5]}")
    print(f"✓ Class balance: {yc_tr.mean():.2%} up-days in train")
