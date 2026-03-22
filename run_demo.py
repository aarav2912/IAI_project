"""
Quick demo — runs the full pipeline in ~60 seconds.
For full training: python train.py --epochs 100
"""
import subprocess, sys
subprocess.run([
    sys.executable, "train.py",
    "--epochs", "20",
    "--batch_size", "64",
    "--patience", "8",
    "--d_model", "64",
    "--n_heads", "4",
    "--n_layers", "2",
    "--d_ff", "256",
    "--lstm_hidden", "64,32",
], check=True)
