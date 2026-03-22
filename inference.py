"""
Inference Script
================
Load trained models and make predictions on:
  - A specific crisis event dataset
  - Custom OHLCV + macro + war feature input

Usage:
    python inference.py --model transformer --event RussiaUkraine_2022
    python inference.py --model lstm --event COVID19_2020
"""

import sys
import os
import argparse
import numpy as np
import pandas as pd
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.preprocessor import CrisisDataPreprocessor, FEATURE_GROUPS, ALL_FEATURES
from models.lstm_model import LSTMModel
from models.transformer_model import TransformerModel


def load_event_data(event_name: str, data_dir: str = "data/raw") -> pd.DataFrame:
    path = os.path.join(data_dir, f"{event_name}.csv")
    if not os.path.exists(path):
        available = [f.replace(".csv", "") for f in os.listdir(data_dir)
                     if f.endswith(".csv") and f != "COMBINED_ALL_CRISES.csv"]
        raise FileNotFoundError(
            f"Event '{event_name}' not found.\nAvailable events:\n" +
            "\n".join(f"  - {e}" for e in sorted(available))
        )
    df = pd.read_csv(path, index_col="date", parse_dates=True)
    return df


def predict(
    model,
    preprocessor: CrisisDataPreprocessor,
    df: pd.DataFrame,
    war_feature_idx=None,
    batch_size: int = 64,
) -> pd.DataFrame:
    """Run inference on a dataframe and return predictions."""
    X, y_reg, y_cls, meta = preprocessor.transform_sequences(df)

    # Collect predictions
    reg_preds, cls_preds = [], []
    for s in range(0, len(X), batch_size):
        e = min(s + batch_size, len(X))
        Xb = X[s:e]

        if isinstance(model, LSTMModel):
            war_sig = Xb[:, :, war_feature_idx] if war_feature_idx is not None else None
            rp, cp, _ = model.forward(Xb, war_sig, training=False)
        else:
            rp, cp, _ = model.forward(Xb, training=False)

        reg_preds.append(rp.squeeze())
        cls_preds.append(cp.squeeze())

    reg_preds = np.concatenate(reg_preds)
    cls_preds = np.concatenate(cls_preds)

    out = pd.DataFrame({
        "predicted_return":    reg_preds,
        "actual_return":       y_reg,
        "predicted_direction": (cls_preds > 0.5).astype(int),
        "actual_direction":    y_cls.astype(int),
        "direction_prob":      cls_preds,
        "signal":              np.where(cls_preds > 0.5, "BUY", "HOLD"),
    }, index=meta.index)

    return out


def print_inference_report(predictions: pd.DataFrame, event: str):
    p = predictions
    n = len(p)
    acc = (p["predicted_direction"] == p["actual_direction"]).mean()
    correct_up   = ((p["predicted_direction"] == 1) & (p["actual_direction"] == 1)).sum()
    correct_down = ((p["predicted_direction"] == 0) & (p["actual_direction"] == 0)).sum()
    mae = np.abs(p["predicted_return"] - p["actual_return"]).mean()

    # Strategy P&L
    strat_ret = p["predicted_direction"] * p["actual_return"]
    ann_return = strat_ret.mean() * 252
    cum_strat  = (1 + strat_ret).cumprod().iloc[-1] - 1

    print(f"\n{'='*60}")
    print(f"  Inference Report: {event}")
    print(f"{'='*60}")
    print(f"  Predictions: {n}")
    print(f"  Date range: {p.index[0].date()} → {p.index[-1].date()}")
    print(f"\n  Directional Accuracy : {acc:.2%}")
    print(f"  Correct UP calls     : {correct_up}")
    print(f"  Correct DOWN calls   : {correct_down}")
    print(f"  Return MAE           : {mae:.6f}")
    print(f"\n  Strategy Performance:")
    print(f"    Ann. Return        : {ann_return:.2%}")
    print(f"    Cumulative Return  : {cum_strat:.2%}")
    print(f"\n  Last 10 predictions:")
    pd.set_option("display.float_format", "{:.4f}".format)
    print(p[["predicted_return", "actual_return",
             "direction_prob", "signal"]].tail(10).to_string())
    print(f"{'='*60}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model",  type=str, default="transformer",
                   choices=["lstm", "transformer"])
    p.add_argument("--event",  type=str, default="COVID19_2020")
    p.add_argument("--seq_len", type=int, default=60)
    p.add_argument("--preprocessor", type=str,
                   default="data/processed/preprocessor.pkl")
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--save_predictions", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()

    # Load preprocessor
    if not os.path.exists(args.preprocessor):
        print("Preprocessor not found. Run train.py first.")
        sys.exit(1)

    preprocessor = CrisisDataPreprocessor.load(args.preprocessor)
    print(f"Preprocessor loaded. Features: {len(preprocessor.feature_cols)}")

    # Load event data
    print(f"Loading event: {args.event}")
    df = load_event_data(args.event)

    # Filter to available feature cols
    available_cols = ALL_FEATURES + ["next_day_return", "direction", "event", "market_regime", "region"]
    df = df[[c for c in available_cols if c in df.columns]].dropna()
    print(f"Event data: {df.shape} ({df.index[0].date()} → {df.index[-1].date()})")

    # Load model
    ckpt_path = args.checkpoint
    if ckpt_path is None:
        ckpt_path = f"checkpoints/{args.model}/best_model.json"

    if not os.path.exists(ckpt_path):
        print(f"No checkpoint found at {ckpt_path}. Run train.py first.")
        print("Running with fresh (untrained) model for demonstration.")
        n_features = len(preprocessor.feature_cols)
        war_feature_indices = [
            i for i, f in enumerate(preprocessor.feature_cols)
            if f in FEATURE_GROUPS["war"]
        ]

        if args.model == "lstm":
            model = LSTMModel(input_size=n_features)
            war_idx = (preprocessor.feature_cols.index("war_intensity")
                       if "war_intensity" in preprocessor.feature_cols else None)
        else:
            model = TransformerModel(
                input_size=n_features,
                d_model=64, n_heads=4, n_layers=2, d_ff=256,
                n_war_features=len(war_feature_indices),
                war_feature_indices=war_feature_indices,
            )
            war_idx = None
    else:
        if args.model == "lstm":
            model = LSTMModel.load_config(ckpt_path)
            war_idx = (preprocessor.feature_cols.index("war_intensity")
                       if "war_intensity" in preprocessor.feature_cols else None)
        else:
            model = TransformerModel.load_config(ckpt_path)
            war_idx = None
        print(f"Model loaded from {ckpt_path}")

    # Run inference
    print(f"Running inference on {args.event}...")
    predictions = predict(model, preprocessor, df, war_feature_idx=war_idx)
    print_inference_report(predictions, args.event)

    if args.save_predictions:
        out_path = f"outputs/{args.model}_{args.event}_predictions.csv"
        os.makedirs("outputs", exist_ok=True)
        predictions.to_csv(out_path)
        print(f"Predictions saved → {out_path}")


if __name__ == "__main__":
    main()
