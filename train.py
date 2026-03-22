"""
Main Training Script — Optimized for Speed
===========================================
Key optimizations vs original:
  - Vectorized batch operations (no Python loops over time steps in evaluation)
  - Reduced default hidden sizes for fast iteration
  - Epoch logging every epoch (not every 5)
  - --fast flag for quick demo run

Usage:
    python train.py                         # default: 50 epochs, fast settings
    python train.py --epochs 100            # full run
    python train.py --model lstm            # LSTM only
    python train.py --model transformer     # Transformer only
"""

import sys, os, argparse, numpy as np, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.generate_datasets import generate_all_datasets
from data.preprocessor import load_and_prepare, FEATURE_GROUPS
from models.lstm_model import LSTMModel
from models.transformer_model import TransformerModel
from evaluation.metrics import evaluate_model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",      type=int,   default=50)
    p.add_argument("--seq_len",     type=int,   default=30,   help="Shorter=faster (30 vs 60)")
    p.add_argument("--batch_size",  type=int,   default=128,  help="Larger=faster")
    p.add_argument("--patience",    type=int,   default=8)
    p.add_argument("--lstm_hidden", type=str,   default="64,32")
    p.add_argument("--d_model",     type=int,   default=64)
    p.add_argument("--n_heads",     type=int,   default=4)
    p.add_argument("--n_layers",    type=int,   default=2)
    p.add_argument("--d_ff",        type=int,   default=128)
    p.add_argument("--dropout",     type=float, default=0.2)
    p.add_argument("--lr",          type=float, default=1e-3)
    p.add_argument("--feature_set", type=str,   default="all")
    p.add_argument("--skip_generate", action="store_true")
    p.add_argument("--model",       type=str,   default="both",
                   choices=["lstm", "transformer", "both"])
    p.add_argument("--output_dir",  type=str,   default="outputs")
    p.add_argument("--fast",        action="store_true",
                   help="Ultra-fast demo: 10 epochs, tiny model, 2000 samples")
    return p.parse_args()


def main():
    args = parse_args()

    if args.fast:
        args.epochs     = 10
        args.seq_len    = 20
        args.batch_size = 256
        args.lstm_hidden = "32,16"
        args.d_model    = 32
        args.n_heads    = 2
        args.n_layers   = 1
        args.d_ff       = 64
        print("⚡ FAST MODE — 10 epochs, tiny model")

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs("checkpoints/lstm", exist_ok=True)
    os.makedirs("checkpoints/transformer", exist_ok=True)

    t_start = time.time()
    print("\n" + "█"*60)
    print("  WAR & CRISIS MARKET PREDICTOR")
    print("  LSTM + Transformer | Pure NumPy")
    print("█"*60)

    # ── 1. Data ──────────────────────────────────────────────────
    if not args.skip_generate:
        print("\n[1/5] Generating datasets...")
        generate_all_datasets("data/raw")
    else:
        print("\n[1/5] Skipping generation (already done)")

    # ── 2. Preprocess ─────────────────────────────────────────────
    print("\n[2/5] Preprocessing...")
    data = load_and_prepare(
        data_dir="data/raw",
        seq_len=args.seq_len,
        feature_set=args.feature_set,
        preprocessor_save_path="data/processed/preprocessor.pkl",
        verbose=True,
    )

    X_tr,  yr_tr,  yc_tr,  m_tr  = data["train"]
    X_val, yr_val, yc_val, m_val = data["val"]
    X_te,  yr_te,  yc_te,  m_te  = data["test"]
    n_features   = data["n_features"]
    feature_cols = data["feature_cols"]

    # Sub-sample in fast mode
    if args.fast:
        X_tr,  yr_tr,  yc_tr  = X_tr[:2000],  yr_tr[:2000],  yc_tr[:2000]
        X_val, yr_val, yc_val = X_val[:400],  yr_val[:400],  yc_val[:400]
        X_te,  yr_te,  yc_te  = X_te[:400],   yr_te[:400],   yc_te[:400]
        print(f"  Fast mode: using {len(X_tr)} train / {len(X_val)} val / {len(X_te)} test samples")

    war_idx_list = [i for i,f in enumerate(feature_cols) if f in FEATURE_GROUPS["war"]]
    war_int_idx  = feature_cols.index("war_intensity") if "war_intensity" in feature_cols else None
    n_war        = len(war_idx_list)

    results = {}

    # ── 3. LSTM ───────────────────────────────────────────────────
    if args.model in ("lstm", "both"):
        print(f"\n[3/5] Training LSTM  (seq={args.seq_len}, hidden={args.lstm_hidden}, "
              f"batch={args.batch_size}, epochs={args.epochs})")
        lstm_hidden = [int(x) for x in args.lstm_hidden.split(",")]

        lstm = LSTMModel(
            input_size=n_features,
            hidden_sizes=lstm_hidden,
            dense_sizes=[lstm_hidden[-1], lstm_hidden[-1]//2],
            dropout=args.dropout,
            use_layer_norm=True,
            use_war_gating=True,
            lr=args.lr,
            weight_decay=1e-4,
            seed=42,
        )

        lstm.fit(
            X_tr, yr_tr, yc_tr,
            X_val, yr_val, yc_val,
            epochs=args.epochs,
            batch_size=args.batch_size,
            patience=args.patience,
            war_feature_idx=war_int_idx,
            checkpoint_dir="checkpoints/lstm",
            verbose=True,
        )

        print("\n[4a/5] Evaluating LSTM...")
        lstm_test = lstm.evaluate(X_te, yr_te, yc_te, war_feature_idx=war_int_idx)
        lstm_res = evaluate_model(
            yr_te, yc_te,
            lstm_test["reg_preds"], lstm_test["cls_preds"],
            meta=m_te, model_name="LSTM (War-Gated)",
            save_path=os.path.join(args.output_dir, "lstm_results.json"),
        )
        results["lstm"] = lstm_res
        with open(os.path.join(args.output_dir, "lstm_history.json"), "w") as f:
            json.dump(lstm.history, f, indent=2)

    # ── 4. Transformer ────────────────────────────────────────────
    if args.model in ("transformer", "both"):
        step = "[4/5]" if args.model == "transformer" else "[4b/5]"
        print(f"\n{step} Training Transformer  (d_model={args.d_model}, "
              f"heads={args.n_heads}, layers={args.n_layers})")

        tf = TransformerModel(
            input_size=n_features,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            d_ff=args.d_ff,
            dropout=args.dropout,
            n_war_features=n_war,
            war_feature_indices=war_idx_list,
            use_adaptive_fusion=True,
            use_regime_signal=True,
            lr=args.lr,
            weight_decay=1e-4,
            seed=42,
        )

        tf.fit(
            X_tr, yr_tr, yc_tr,
            X_val, yr_val, yc_val,
            epochs=args.epochs,
            batch_size=args.batch_size,
            patience=args.patience,
            checkpoint_dir="checkpoints/transformer",
            verbose=True,
        )

        print("\n[5/5] Evaluating Transformer...")
        tf_test = tf.evaluate(X_te, yr_te, yc_te)
        tf_res = evaluate_model(
            yr_te, yc_te,
            tf_test["reg_preds"], tf_test["cls_preds"],
            meta=m_te, model_name="Transformer (Adaptive Fusion + Regime Signal)",
            save_path=os.path.join(args.output_dir, "transformer_results.json"),
        )
        results["transformer"] = tf_res
        with open(os.path.join(args.output_dir, "transformer_history.json"), "w") as f:
            json.dump(tf.history, f, indent=2)

    # ── 5. Comparison ─────────────────────────────────────────────
    if len(results) > 1:
        metrics = ["accuracy","f1","auc_roc","directional_acc",
                   "mae","r2","strategy_sharpe","strategy_max_dd"]
        print(f"\n{'='*60}")
        print("  FINAL COMPARISON")
        print(f"{'='*60}")
        print(f"  {'Metric':<25} {'LSTM':>12} {'Transformer':>15}")
        print(f"  {'-'*52}")
        for m in metrics:
            lv = results.get("lstm",{}).get(m, float("nan"))
            tv = results.get("transformer",{}).get(m, float("nan"))
            print(f"  {m:<25} {lv:>12.4f} {tv:>15.4f}")
        with open(os.path.join(args.output_dir,"comparison_report.json"),"w") as f:
            json.dump({m:{"lstm":results.get("lstm",{}).get(m),
                          "transformer":results.get("transformer",{}).get(m)}
                       for m in metrics}, f, indent=2)

    print(f"\n{'█'*60}")
    print(f"  Done in {(time.time()-t_start)/60:.1f} minutes")
    print(f"  Outputs → {args.output_dir}/")
    print(f"{'█'*60}\n")


if __name__ == "__main__":
    main()
