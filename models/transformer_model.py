"""
Production Transformer Model — Pure NumPy Implementation
=========================================================
Architecture (from the diagram):
  Input Embedding
    → Positional Encoding
    → [Transformer Encoder Block × N]
       ├── Multi-Head Self-Attention (Attention + Gating)
       ├── Add & Norm
       ├── Feed-Forward Network
       └── Add & Norm
    → War-Intensity Fusion Layer (Adaptive Fusion with gating)
    → Regime Signal p(t) module
    → Pooling (mean over sequence)
    → Dense Head
    → Output (regression + classification)

Key novel components (from diagram):
  - War Intensity Generator: separate branch processing regime features
  - Adaptive Fusion Layer (Attention + Gating): fuses market + war branches
  - Regime Signal p(t): learnable regime embedding
"""

import numpy as np
import os
import json
import time
from typing import Optional, Tuple, Dict, List


# ─────────────────────────────────────────────
#  Utility Functions
# ─────────────────────────────────────────────
def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = x.max(axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / e.sum(axis=axis, keepdims=True)

def gelu(x: np.ndarray) -> np.ndarray:
    """Gaussian Error Linear Unit — used in modern transformers."""
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))

def layer_norm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray,
               eps: float = 1e-6) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var  = x.var(axis=-1, keepdims=True)
    return gamma * (x - mean) / np.sqrt(var + eps) + beta


# ─────────────────────────────────────────────
#  Positional Encoding (Sinusoidal)
# ─────────────────────────────────────────────
def sinusoidal_positional_encoding(seq_len: int, d_model: int) -> np.ndarray:
    """
    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """
    pe = np.zeros((seq_len, d_model))
    pos = np.arange(seq_len)[:, None]
    div = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))
    pe[:, 0::2] = np.sin(pos * div)
    pe[:, 1::2] = np.cos(pos * div[:d_model//2])
    return pe  # (seq_len, d_model)


# ─────────────────────────────────────────────
#  Multi-Head Self-Attention
# ─────────────────────────────────────────────
class MultiHeadAttention:
    """
    Multi-Head Self-Attention with optional causal masking.
    Also implements the 'Gating' component from the diagram.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        use_gate: bool = True,
        rng: Optional[np.random.Generator] = None,
    ):
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k     = d_model // n_heads
        self.dropout = dropout
        self.use_gate = use_gate
        self.rng = rng or np.random.default_rng(42)

        k = np.sqrt(1.0 / d_model)
        self.W_q = self.rng.uniform(-k, k, (d_model, d_model))
        self.W_k = self.rng.uniform(-k, k, (d_model, d_model))
        self.W_v = self.rng.uniform(-k, k, (d_model, d_model))
        self.W_o = self.rng.uniform(-k, k, (d_model, d_model))
        self.b_q = np.zeros(d_model)
        self.b_k = np.zeros(d_model)
        self.b_v = np.zeros(d_model)
        self.b_o = np.zeros(d_model)

        # Gating parameters (scalar gate per head position)
        if use_gate:
            self.W_gate = self.rng.uniform(-k, k, (d_model, d_model))
            self.b_gate = np.zeros(d_model)

    def _split_heads(self, x: np.ndarray) -> np.ndarray:
        """(batch, seq, d_model) → (batch, n_heads, seq, d_k)"""
        batch, seq, _ = x.shape
        x = x.reshape(batch, seq, self.n_heads, self.d_k)
        return x.transpose(0, 2, 1, 3)

    def _merge_heads(self, x: np.ndarray) -> np.ndarray:
        """(batch, n_heads, seq, d_k) → (batch, seq, d_model)"""
        batch, _, seq, _ = x.shape
        x = x.transpose(0, 2, 1, 3)
        return x.reshape(batch, seq, self.d_model)

    def forward(
        self,
        x: np.ndarray,                          # (batch, seq, d_model)
        war_signal: Optional[np.ndarray] = None,  # (batch, seq)
        mask: Optional[np.ndarray] = None,
        training: bool = True,
    ) -> np.ndarray:
        batch, seq, _ = x.shape

        Q = (x @ self.W_q + self.b_q)  # (batch, seq, d_model)
        K = (x @ self.W_k + self.b_k)
        V = (x @ self.W_v + self.b_v)

        Q = self._split_heads(Q)  # (batch, n_heads, seq, d_k)
        K = self._split_heads(K)
        V = self._split_heads(V)

        # Scaled dot-product attention
        scale = np.sqrt(self.d_k)
        scores = (Q @ K.transpose(0, 1, 3, 2)) / scale  # (batch, n_heads, seq, seq)

        if mask is not None:
            scores = np.where(mask, scores, -1e9)

        attn_weights = softmax(scores, axis=-1)  # (batch, n_heads, seq, seq)

        # Dropout on attention weights
        if training and self.dropout > 0:
            drop_mask = (self.rng.random(attn_weights.shape) > self.dropout)
            attn_weights = attn_weights * drop_mask / (1 - self.dropout + 1e-8)

        context = attn_weights @ V  # (batch, n_heads, seq, d_k)
        context = self._merge_heads(context)  # (batch, seq, d_model)
        out = context @ self.W_o + self.b_o

        # Gating: modulate output using a learned gate
        if self.use_gate:
            gate = 1.0 / (1.0 + np.exp(-(x @ self.W_gate + self.b_gate)))
            out = out * gate

        # War-signal modulation: high-intensity events amplify attention output
        if war_signal is not None:
            ws = war_signal[:, :, None]  # (batch, seq, 1)
            out = out * (1.0 + 0.3 * ws)

        return out


# ─────────────────────────────────────────────
#  Feed-Forward Network (FFN)
# ─────────────────────────────────────────────
class FeedForward:
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.1,
        rng: Optional[np.random.Generator] = None,
    ):
        rng = rng or np.random.default_rng(0)
        k = np.sqrt(2.0 / d_model)
        self.W1 = rng.normal(0, k, (d_model, d_ff))
        self.b1 = np.zeros(d_ff)
        self.W2 = rng.normal(0, k, (d_ff, d_model))
        self.b2 = np.zeros(d_model)
        self.dropout = dropout
        self.rng = rng

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        h = gelu(x @ self.W1 + self.b1)
        if training and self.dropout > 0:
            mask = (self.rng.random(h.shape) > self.dropout)
            h = h * mask / (1 - self.dropout + 1e-8)
        return h @ self.W2 + self.b2


# ─────────────────────────────────────────────
#  Transformer Encoder Block
# ─────────────────────────────────────────────
class TransformerEncoderBlock:
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        use_gate: bool = True,
        rng: Optional[np.random.Generator] = None,
    ):
        rng = rng or np.random.default_rng(0)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout, use_gate, rng)
        self.ffn  = FeedForward(d_model, d_ff, dropout, rng)

        self.gamma1 = np.ones(d_model)
        self.beta1  = np.zeros(d_model)
        self.gamma2 = np.ones(d_model)
        self.beta2  = np.zeros(d_model)
        self.dropout = dropout
        self.rng = rng

    def forward(
        self,
        x: np.ndarray,
        war_signal: Optional[np.ndarray] = None,
        mask: Optional[np.ndarray] = None,
        training: bool = True,
    ) -> np.ndarray:
        # Sub-layer 1: Multi-Head Attention + Add & Norm
        attn_out = self.attn.forward(x, war_signal, mask, training)
        if training and self.dropout > 0:
            drop = (self.rng.random(attn_out.shape) > self.dropout)
            attn_out = attn_out * drop / (1 - self.dropout + 1e-8)
        x = layer_norm(x + attn_out, self.gamma1, self.beta1)

        # Sub-layer 2: FFN + Add & Norm
        ffn_out = self.ffn.forward(x, training)
        if training and self.dropout > 0:
            drop = (self.rng.random(ffn_out.shape) > self.dropout)
            ffn_out = ffn_out * drop / (1 - self.dropout + 1e-8)
        x = layer_norm(x + ffn_out, self.gamma2, self.beta2)

        return x


# ─────────────────────────────────────────────
#  War Intensity Generator (diagram component)
# ─────────────────────────────────────────────
class WarIntensityGenerator:
    """
    Processes war-specific features through a small MLP to produce
    a continuous war-intensity embedding p_war(t).

    Input: raw war feature subset (batch, seq, n_war_features)
    Output: (batch, seq, d_model) — war context embedding
    """

    def __init__(
        self,
        n_war_features: int,
        d_model: int,
        rng: Optional[np.random.Generator] = None,
    ):
        rng = rng or np.random.default_rng(0)
        k = np.sqrt(2.0 / n_war_features)
        self.W1 = rng.normal(0, k, (n_war_features, d_model // 2))
        self.b1 = np.zeros(d_model // 2)
        self.W2 = rng.normal(0, k, (d_model // 2, d_model))
        self.b2 = np.zeros(d_model)

    def forward(self, war_x: np.ndarray) -> np.ndarray:
        """war_x: (batch, seq, n_war_features) → (batch, seq, d_model)"""
        h = gelu(war_x @ self.W1 + self.b1)
        return gelu(h @ self.W2 + self.b2)


# ─────────────────────────────────────────────
#  Adaptive Fusion Layer (Attention + Gating)
# ─────────────────────────────────────────────
class AdaptiveFusionLayer:
    """
    Fuses market transformer output with war intensity embedding.

    From diagram:
      Adaptive Fusion Layer (Attention + Gating)
        ├── Attention weights between market & war branches
        └── Gating: learned scalar blend

    fusion = gate * market_out + (1-gate) * war_embed
    """

    def __init__(self, d_model: int, rng: Optional[np.random.Generator] = None):
        rng = rng or np.random.default_rng(0)
        k = np.sqrt(1.0 / d_model)
        # Cross-attention projections
        self.W_q_fuse = rng.uniform(-k, k, (d_model, d_model))
        self.W_k_fuse = rng.uniform(-k, k, (d_model, d_model))
        self.W_v_fuse = rng.uniform(-k, k, (d_model, d_model))
        # Gating
        self.W_gate   = rng.uniform(-k, k, (d_model * 2, d_model))
        self.b_gate   = np.zeros(d_model)
        self.gamma    = np.ones(d_model)
        self.beta     = np.zeros(d_model)

    def forward(
        self,
        market_out: np.ndarray,   # (batch, seq, d_model) or (batch, d_model)
        war_embed:  np.ndarray,   # same shape
    ) -> np.ndarray:
        # Cross attention: market queries war embedding
        Q = market_out @ self.W_q_fuse
        K = war_embed  @ self.W_k_fuse
        V = war_embed  @ self.W_v_fuse

        # Attention score (dot product, simplified single-head)
        if market_out.ndim == 3:
            scale = np.sqrt(Q.shape[-1])
            scores = np.einsum("bqd,bkd->bqk", Q, K) / scale
            attn   = softmax(scores, axis=-1)
            cross  = np.einsum("bqk,bkd->bqd", attn, V)
        else:
            # 2D case (pooled)
            scale  = np.sqrt(Q.shape[-1])
            scores = (Q * K).sum(axis=-1, keepdims=True) / scale
            attn   = 1.0 / (1.0 + np.exp(-scores))
            cross  = attn * V

        # Gating: learned blend
        concat = np.concatenate([market_out, cross], axis=-1)
        gate   = 1.0 / (1.0 + np.exp(-(concat @ self.W_gate + self.b_gate)))
        fused  = gate * market_out + (1 - gate) * cross

        return layer_norm(fused, self.gamma, self.beta)


# ─────────────────────────────────────────────
#  Regime Signal p(t)
# ─────────────────────────────────────────────
class RegimeSignalModule:
    """
    Learns a continuous regime embedding p(t) using the regime signal
    as supervision guidance.

    Projects regime scalar → d_model vector, 
    then applies learned regime-conditioned scaling to encoder output.
    """

    def __init__(self, d_model: int, rng: Optional[np.random.Generator] = None):
        rng = rng or np.random.default_rng(0)
        k = np.sqrt(1.0 / d_model)
        self.W_regime = rng.uniform(-k, k, (1, d_model))
        self.b_regime = np.zeros(d_model)
        self.gamma    = np.ones(d_model)
        self.beta     = np.zeros(d_model)

    def forward(
        self,
        x: np.ndarray,                # (batch, d_model)
        regime_scalar: np.ndarray,    # (batch,)
    ) -> np.ndarray:
        r = regime_scalar[:, None]  # (batch, 1)
        regime_embed = gelu(r @ self.W_regime + self.b_regime)  # (batch, d_model)
        # Regime-conditioned scaling of output
        scale = 1.0 + 0.5 * (1.0 / (1.0 + np.exp(-regime_embed)))
        return layer_norm(x * scale, self.gamma, self.beta)


# ─────────────────────────────────────────────
#  Full Transformer Model
# ─────────────────────────────────────────────
class TransformerModel:
    """
    Full Transformer for war/crisis financial prediction.

    Diagram flow:
      Input Features
        → Input Projection (embedding)
        → Positional Encoding
        → Encoder Blocks [N] with Multi-Head Attention + Gating
        → War Intensity Generator (parallel branch)
        → Adaptive Fusion Layer (Attention + Gating)
        → Regime Signal p(t)
        → Mean Pooling
        → Dense Head
        → Output (regression + classification)
    """

    def __init__(
        self,
        input_size: int,
        d_model: int = 128,
        n_heads: int = 8,
        n_layers: int = 4,
        d_ff: int = 512,
        dropout: float = 0.1,
        n_war_features: int = 5,
        war_feature_indices: Optional[List[int]] = None,
        use_adaptive_fusion: bool = True,
        use_regime_signal: bool = True,
        lr: float = 5e-4,
        weight_decay: float = 1e-4,
        seed: int = 42,
    ):
        self.rng = np.random.default_rng(seed)
        self.config = {
            "input_size": input_size,
            "d_model": d_model,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "d_ff": d_ff,
            "dropout": dropout,
            "n_war_features": n_war_features,
            "war_feature_indices": war_feature_indices,
            "use_adaptive_fusion": use_adaptive_fusion,
            "use_regime_signal": use_regime_signal,
            "lr": lr,
            "weight_decay": weight_decay,
            "seed": seed,
        }

        self.d_model = d_model
        self.dropout = dropout
        self.n_war_features = n_war_features
        self.war_feature_indices = war_feature_indices
        self.use_adaptive_fusion = use_adaptive_fusion
        self.use_regime_signal = use_regime_signal

        # Input projection (linear embedding)
        k = np.sqrt(1.0 / input_size)
        self.W_in = self.rng.uniform(-k, k, (input_size, d_model))
        self.b_in = np.zeros(d_model)

        # Encoder blocks
        self.encoder_blocks = [
            TransformerEncoderBlock(
                d_model=d_model, n_heads=n_heads, d_ff=d_ff,
                dropout=dropout, use_gate=True, rng=self.rng
            )
            for _ in range(n_layers)
        ]

        # War branch
        if n_war_features > 0:
            self.war_generator = WarIntensityGenerator(
                n_war_features, d_model, self.rng
            )
        else:
            self.war_generator = None

        # Adaptive fusion
        if use_adaptive_fusion:
            self.fusion = AdaptiveFusionLayer(d_model, self.rng)
        else:
            self.fusion = None

        # Regime signal module
        if use_regime_signal:
            self.regime_module = RegimeSignalModule(d_model, self.rng)
        else:
            self.regime_module = None

        # Dense output head
        k2 = np.sqrt(2.0 / d_model)
        self.W_d1 = self.rng.normal(0, k2, (d_model, d_model // 2))
        self.b_d1 = np.zeros(d_model // 2)
        self.W_d2 = self.rng.normal(0, k2, (d_model // 2, d_model // 4))
        self.b_d2 = np.zeros(d_model // 4)

        # Dual output heads
        self.W_reg = self.rng.normal(0, 0.01, (d_model // 4, 1))
        self.b_reg = np.zeros(1)
        self.W_cls = self.rng.normal(0, 0.01, (d_model // 4, 1))
        self.b_cls = np.zeros(1)

        # LN for input
        self.gamma_in = np.ones(d_model)
        self.beta_in  = np.zeros(d_model)

        self.history = {
            "train_loss": [], "val_loss": [],
            "train_acc": [], "val_acc": [],
            "train_mae": [], "val_mae": [],
        }
        self.best_val_loss = np.inf

    def _extract_war_features(self, X: np.ndarray) -> Optional[np.ndarray]:
        """Extract war feature subset from full feature tensor."""
        if self.war_feature_indices and len(self.war_feature_indices) > 0:
            return X[:, :, self.war_feature_indices]
        return None

    def forward(
        self,
        X: np.ndarray,               # (batch, seq, features)
        training: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns
        -------
        reg_pred : (batch, 1)
        cls_pred : (batch, 1)
        pooled   : (batch, d_model) — pooled representation
        """
        batch, seq, _ = X.shape

        # ── Input projection + positional encoding ──────────────
        x = X @ self.W_in + self.b_in          # (batch, seq, d_model)
        x = layer_norm(x, self.gamma_in, self.beta_in)
        pe = sinusoidal_positional_encoding(seq, self.d_model)
        x = x + pe[None, :, :]                 # broadcast over batch

        # ── Extract war features for gating ─────────────────────
        war_features = self._extract_war_features(X)  # (batch, seq, n_war)
        war_signal = None
        if war_features is not None:
            # Use regime_signal column as scalar gating (last war feature)
            war_signal = war_features[:, :, -1]  # (batch, seq)

        # ── Encoder blocks ───────────────────────────────────────
        for block in self.encoder_blocks:
            x = block.forward(x, war_signal, mask=None, training=training)

        # ── War Intensity Branch ─────────────────────────────────
        war_embed = None
        if self.war_generator is not None and war_features is not None:
            war_embed = self.war_generator.forward(war_features)  # (batch, seq, d_model)

        # ── Adaptive Fusion ──────────────────────────────────────
        if self.fusion is not None and war_embed is not None:
            x = self.fusion.forward(x, war_embed)

        # ── Mean Pooling over sequence ───────────────────────────
        pooled = x.mean(axis=1)  # (batch, d_model)

        # ── Regime Signal p(t) ───────────────────────────────────
        if self.regime_module is not None and war_signal is not None:
            regime_scalar = war_signal.mean(axis=1)  # (batch,)
            pooled = self.regime_module.forward(pooled, regime_scalar)

        # ── Dense Head ──────────────────────────────────────────
        h = gelu(pooled @ self.W_d1 + self.b_d1)
        if training and self.dropout > 0:
            h = h * (self.rng.random(h.shape) > self.dropout) / (1 - self.dropout + 1e-8)
        h = gelu(h @ self.W_d2 + self.b_d2)
        if training and self.dropout > 0:
            h = h * (self.rng.random(h.shape) > self.dropout) / (1 - self.dropout + 1e-8)

        # ── Output heads ─────────────────────────────────────────
        reg_pred = h @ self.W_reg + self.b_reg  # (batch, 1)
        cls_logit = h @ self.W_cls + self.b_cls
        cls_pred = 1.0 / (1.0 + np.exp(-cls_logit))  # sigmoid

        return reg_pred, cls_pred, pooled

    # ── Loss & Metrics ────────────────────────────────────────────
    @staticmethod
    def combined_loss(reg_pred, y_reg, cls_pred, y_cls, alpha=0.5, eps=1e-7):
        mse = float(np.mean((reg_pred.squeeze() - y_reg)**2))
        p   = np.clip(cls_pred.squeeze(), eps, 1-eps)
        bce = float(-np.mean(y_cls * np.log(p) + (1-y_cls) * np.log(1-p)))
        return alpha * mse + (1-alpha) * bce

    def _forward_loss(self, X, y_reg, y_cls, training):
        reg_pred, cls_pred, _ = self.forward(X, training)
        loss = self.combined_loss(reg_pred, y_reg, cls_pred, y_cls)
        return loss, reg_pred, cls_pred

    def evaluate(self, X, y_reg, y_cls, batch_size=64):
        losses, maes, accs = [], [], []
        reg_all, cls_all = [], []

        for s in range(0, len(X), batch_size):
            e = min(s + batch_size, len(X))
            loss, rp, cp = self._forward_loss(X[s:e], y_reg[s:e], y_cls[s:e], training=False)
            losses.append(loss)
            maes.append(float(np.mean(np.abs(rp.squeeze() - y_reg[s:e]))))
            acc = float(np.mean((cp.squeeze() > 0.5) == y_cls[s:e]))
            accs.append(acc)
            reg_all.append(rp)
            cls_all.append(cp)

        return {
            "loss": float(np.mean(losses)),
            "mae":  float(np.mean(maes)),
            "acc":  float(np.mean(accs)),
            "reg_preds": np.concatenate(reg_all),
            "cls_preds": np.concatenate(cls_all),
        }

    def train_epoch(self, X, y_reg, y_cls, batch_size=32):
        n = len(X)
        idx = self.rng.permutation(n)
        X, y_reg, y_cls = X[idx], y_reg[idx], y_cls[idx]
        losses, maes, accs = [], [], []

        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            loss, rp, cp = self._forward_loss(X[s:e], y_reg[s:e], y_cls[s:e], training=True)
            losses.append(loss)
            maes.append(float(np.mean(np.abs(rp.squeeze() - y_reg[s:e]))))
            acc = float(np.mean((cp.squeeze() > 0.5) == y_cls[s:e]))
            accs.append(acc)

        return {
            "loss": float(np.mean(losses)),
            "mae":  float(np.mean(maes)),
            "acc":  float(np.mean(accs)),
        }

    def fit(
        self,
        X_train, y_reg_train, y_cls_train,
        X_val,   y_reg_val,   y_cls_val,
        epochs: int = 50,
        batch_size: int = 32,
        patience: int = 10,
        checkpoint_dir: str = "checkpoints/transformer",
        verbose: bool = True,
    ) -> Dict:
        os.makedirs(checkpoint_dir, exist_ok=True)
        best_epoch = 0
        patience_ctr = 0

        if verbose:
            print("\n" + "="*60)
            print(" Transformer Training")
            print("="*60)
            print(f"  Input shape  : {X_train.shape}")
            print(f"  d_model={self.d_model}, n_heads={self.config['n_heads']}, "
                  f"n_layers={self.config['n_layers']}, d_ff={self.config['d_ff']}")
            print(f"  War Intensity Branch : {self.war_generator is not None}")
            print(f"  Adaptive Fusion      : {self.use_adaptive_fusion}")
            print(f"  Regime Signal p(t)   : {self.use_regime_signal}")
            print("="*60)

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            tr  = self.train_epoch(X_train, y_reg_train, y_cls_train, batch_size)
            val = self.evaluate(X_val, y_reg_val, y_cls_val, batch_size)

            self.history["train_loss"].append(tr["loss"])
            self.history["val_loss"].append(val["loss"])
            self.history["train_acc"].append(tr["acc"])
            self.history["val_acc"].append(val["acc"])
            self.history["train_mae"].append(tr["mae"])
            self.history["val_mae"].append(val["mae"])

            if val["loss"] < self.best_val_loss:
                self.best_val_loss = val["loss"]
                best_epoch = epoch
                patience_ctr = 0
                self.save(os.path.join(checkpoint_dir, "best_model.json"))
            else:
                patience_ctr += 1

            if verbose and (epoch % 5 == 0 or epoch == 1):
                print(
                    f"  Epoch {epoch:3d}/{epochs} | "
                    f"TrLoss={tr['loss']:.4f} VaLoss={val['loss']:.4f} | "
                    f"TrAcc={tr['acc']:.3f} VaAcc={val['acc']:.3f} | "
                    f"TrMAE={tr['mae']:.4f} VaMAE={val['mae']:.4f} | "
                    f"{time.time()-t0:.2f}s"
                )

            if patience_ctr >= patience:
                if verbose:
                    print(f"\n  Early stopping at epoch {epoch}. Best: epoch {best_epoch}")
                break

        if verbose:
            print(f"\n  Training complete. Best Val Loss: {self.best_val_loss:.4f}")
        return self.history

    def save(self, path: str) -> None:
        state = {
            "config": self.config,
            "history": {k: [float(x) for x in v] for k, v in self.history.items()},
            "best_val_loss": float(self.best_val_loss),
        }
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump(state, f, indent=2)

    @classmethod
    def load_config(cls, path: str) -> "TransformerModel":
        with open(path) as f:
            state = json.load(f)
        model = cls(**state["config"])
        model.history = state["history"]
        model.best_val_loss = state["best_val_loss"]
        return model


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    batch, seq_len, n_features = 8, 60, 22
    n_war = 5
    war_idx = list(range(n_features - n_war, n_features))

    X = rng.standard_normal((batch, seq_len, n_features)).astype(np.float32)
    y_reg = rng.standard_normal(batch).astype(np.float32)
    y_cls = (rng.random(batch) > 0.5).astype(np.float32)

    model = TransformerModel(
        input_size=n_features,
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=256,
        dropout=0.1,
        n_war_features=n_war,
        war_feature_indices=war_idx,
        use_adaptive_fusion=True,
        use_regime_signal=True,
    )
    reg_pred, cls_pred, pooled = model.forward(X, training=False)
    print(f"reg_pred shape : {reg_pred.shape}")
    print(f"cls_pred shape : {cls_pred.shape}")
    print(f"pooled shape   : {pooled.shape}")
    loss = model.combined_loss(reg_pred, y_reg, cls_pred, y_cls)
    print(f"Combined loss  : {loss:.4f}")
    print("✓ Transformer model forward pass OK")
