"""
Evaluation Suite
================
Metrics:
  - Regression: MAE, RMSE, MAPE, R², Directional Accuracy
  - Classification: Accuracy, Precision, Recall, F1, AUC-ROC
  - Finance: Sharpe Ratio, Max Drawdown, Hit Rate per regime
  - Ablation: Per-event performance breakdown
"""

import numpy as np
import pandas as pd
import json
import os
from typing import Dict, Optional


# ─────────────────────────────────────────────
#  Regression Metrics
# ─────────────────────────────────────────────
def mae(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred)))

def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred)**2)))

def mape(y_true, y_pred, eps=1e-8):
    return float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + eps))) * 100)

def r_squared(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred)**2)
    ss_tot = np.sum((y_true - y_true.mean())**2)
    return float(1 - ss_res / (ss_tot + 1e-10))

def directional_accuracy(y_true, y_pred):
    """% of times predicted sign matches actual sign."""
    return float(np.mean(np.sign(y_true) == np.sign(y_pred)))


# ─────────────────────────────────────────────
#  Classification Metrics
# ─────────────────────────────────────────────
def accuracy(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob > threshold).astype(int)
    return float(np.mean(y_pred == y_true.astype(int)))

def precision_recall_f1(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob > threshold).astype(int)
    y_true = y_true.astype(int)
    tp = np.sum((y_pred == 1) & (y_true == 1))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    prec = tp / (tp + fp + 1e-10)
    rec  = tp / (tp + fn + 1e-10)
    f1   = 2 * prec * rec / (prec + rec + 1e-10)
    return float(prec), float(rec), float(f1)

def auc_roc(y_true, y_prob):
    """Trapezoidal AUC-ROC (no sklearn needed)."""
    y_true = y_true.astype(int)
    thresholds = np.sort(np.unique(y_prob))[::-1]
    tprs, fprs = [0.0], [0.0]
    pos = y_true.sum()
    neg = len(y_true) - pos
    if pos == 0 or neg == 0:
        return 0.5
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        tprs.append(tp / pos)
        fprs.append(fp / neg)
    tprs.append(1.0)
    fprs.append(1.0)
    return float(np.trapezoid(tprs, fprs) if hasattr(np, 'trapezoid') else np.trapz(tprs, fprs))


# ─────────────────────────────────────────────
#  Financial Metrics
# ─────────────────────────────────────────────
def sharpe_ratio(returns: np.ndarray, risk_free: float = 0.02 / 252) -> float:
    """Annualized Sharpe ratio."""
    excess = returns - risk_free
    if excess.std() == 0:
        return 0.0
    return float((excess.mean() / excess.std()) * np.sqrt(252))

def max_drawdown(prices: np.ndarray) -> float:
    """Maximum peak-to-trough drawdown."""
    peak = np.maximum.accumulate(prices)
    dd   = (prices - peak) / (peak + 1e-10)
    return float(dd.min())

def calmar_ratio(returns: np.ndarray) -> float:
    annual_return = returns.mean() * 252
    cum_prices = np.cumprod(1 + returns)
    mdd = abs(max_drawdown(cum_prices))
    return float(annual_return / (mdd + 1e-10))

def strategy_returns(y_true_reg: np.ndarray, cls_preds: np.ndarray) -> np.ndarray:
    """Simulate long/flat strategy: go long when model predicts up-day."""
    position = (cls_preds > 0.5).astype(float)
    return position * y_true_reg


# ─────────────────────────────────────────────
#  Full Evaluation Report
# ─────────────────────────────────────────────
def evaluate_model(
    y_reg_true: np.ndarray,
    y_cls_true: np.ndarray,
    reg_preds:  np.ndarray,
    cls_preds:  np.ndarray,
    meta:       Optional[pd.DataFrame] = None,
    model_name: str = "Model",
    save_path:  Optional[str] = None,
) -> Dict:
    y_reg_true = y_reg_true.flatten()
    y_cls_true = y_cls_true.flatten()
    reg_preds  = reg_preds.flatten()
    cls_preds  = cls_preds.flatten()

    prec, rec, f1 = precision_recall_f1(y_cls_true, cls_preds)
    strat_ret = strategy_returns(y_reg_true, cls_preds)

    results = {
        "model": model_name,
        "n_samples": len(y_reg_true),

        # Regression
        "mae":   mae(y_reg_true, reg_preds),
        "rmse":  rmse(y_reg_true, reg_preds),
        "mape":  mape(y_reg_true, reg_preds),
        "r2":    r_squared(y_reg_true, reg_preds),
        "directional_acc": directional_accuracy(y_reg_true, reg_preds),

        # Classification
        "accuracy":  accuracy(y_cls_true, cls_preds),
        "precision": prec,
        "recall":    rec,
        "f1":        f1,
        "auc_roc":   auc_roc(y_cls_true, cls_preds),

        # Financial
        "strategy_sharpe":     sharpe_ratio(strat_ret),
        "strategy_max_dd":     max_drawdown(np.cumprod(1 + strat_ret)),
        "strategy_calmar":     calmar_ratio(strat_ret),
        "strategy_ann_return": float(strat_ret.mean() * 252),
        "buy_hold_sharpe":     sharpe_ratio(y_reg_true),
    }

    # Per-event breakdown
    if meta is not None and "event" in meta.columns:
        event_results = {}
        meta_reset = meta.reset_index(drop=True)
        n_samples = len(y_reg_true)
        for event in meta_reset["event"].unique():
            mask = meta_reset["event"] == event
            idx  = [i for i in mask[mask].index.tolist() if i < n_samples]
            if len(idx) < 10:
                continue
            e_true_r = y_reg_true[idx]
            e_true_c = y_cls_true[idx]
            e_pred_r = reg_preds[idx]
            e_pred_c = cls_preds[idx]
            ep, er, ef = precision_recall_f1(e_true_c, e_pred_c)
            event_results[event] = {
                "n": len(idx),
                "mae":      mae(e_true_r, e_pred_r),
                "acc":      accuracy(e_true_c, e_pred_c),
                "f1":       ef,
                "dir_acc":  directional_accuracy(e_true_r, e_pred_r),
            }
        results["per_event"] = event_results

    # Print
    print(f"\n{'='*60}")
    print(f"  Evaluation Report: {model_name}")
    print(f"{'='*60}")
    print(f"  Samples: {results['n_samples']}")
    print(f"\n  ── Regression ──────────────────────────────────")
    print(f"  MAE:              {results['mae']:.6f}")
    print(f"  RMSE:             {results['rmse']:.6f}")
    print(f"  R²:               {results['r2']:.4f}")
    print(f"  Directional Acc:  {results['directional_acc']:.3%}")
    print(f"\n  ── Classification ──────────────────────────────")
    print(f"  Accuracy:         {results['accuracy']:.3%}")
    print(f"  Precision:        {results['precision']:.3%}")
    print(f"  Recall:           {results['recall']:.3%}")
    print(f"  F1:               {results['f1']:.4f}")
    print(f"  AUC-ROC:          {results['auc_roc']:.4f}")
    print(f"\n  ── Strategy Performance ────────────────────────")
    print(f"  Sharpe Ratio:     {results['strategy_sharpe']:.3f}")
    print(f"  Max Drawdown:     {results['strategy_max_dd']:.2%}")
    print(f"  Calmar Ratio:     {results['strategy_calmar']:.3f}")
    print(f"  Ann. Return:      {results['strategy_ann_return']:.2%}")
    print(f"  B&H Sharpe:       {results['buy_hold_sharpe']:.3f}")

    if "per_event" in results:
        print(f"\n  ── Per-Event Accuracy ──────────────────────────")
        for ev, m in results["per_event"].items():
            print(f"  {ev[:35]:<35} n={m['n']:4d} | "
                  f"acc={m['acc']:.2%} | f1={m['f1']:.3f} | dir={m['dir_acc']:.2%}")
    print(f"{'='*60}")

    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        # Make per_event serializable
        out = {k: v for k, v in results.items() if k != "per_event"}
        if "per_event" in results:
            out["per_event"] = results["per_event"]
        with open(save_path, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\n  Results saved → {save_path}")

    return results


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    n = 500
    y_reg  = rng.normal(0, 0.01, n)
    y_cls  = (y_reg > 0).astype(float)
    rp     = y_reg + rng.normal(0, 0.005, n)
    cp     = np.clip(y_cls + rng.normal(0, 0.3, n), 0, 1)
    evaluate_model(y_reg, y_cls, rp, cp, model_name="Test")
