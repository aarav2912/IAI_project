# War & Crisis Market Predictor
### LSTM + Transformer with Adaptive War-Intensity Fusion

A production-grade financial prediction system trained on historically calibrated
datasets spanning 14 major global crises (1914–2024).

---

## Architecture (matches the diagram)

```
Input Features (OHLCV + Technical + Macro + War)
         │
         ├──────────────────────────────────────────────────────┐
         │                                                      │
   [LSTM / Transformer Encoder]                    [War Intensity Generator]
   Multi-Head Attention + Gating                  (parallel war branch)
   Regime-conditioned hidden states                        │
         │                                                 │
         └──────────────┬──────────────────────────────────┘
                        │
              [Adaptive Fusion Layer]
              (Cross-Attention + Gating)
                        │
              [Regime Signal p(t)]
                        │
                [Mean Pooling / FC]
                        │
               ┌────────┴────────┐
               │                 │
        [Regression Head]  [Classification Head]
        (next-day return)  (up/down direction)
```

---

## Datasets — 14 Historical Crisis Events

| Event | Period | Market Impact | Source |
|-------|--------|--------------|--------|
| World War I | 1914–1918 | NYSE closed, equities –50% | NBER |
| Great Depression | 1929–1939 | Dow –89% peak to trough | NBER, CRSP |
| World War II | 1939–1945 | Initial –40%, then recovery | Bloomberg |
| 1973 Oil Crisis | 1973–1974 | S&P –46%, oil ×4 | IMF |
| Gulf War | 1990–1991 | S&P –20%, oil +35% | Bloomberg |
| Harshad Mehta Scam | 1992–1993 | BSE Sensex –55% | BSE, RBI |
| Dot-com Bust | 2000–2002 | NASDAQ –78%, S&P –50% | CRSP |
| 9/11 + Afghan War | 2001–2002 | S&P –11.6% in 1 week | Bloomberg |
| Iraq War | 2003 | Initial drop, then +26% in 2003 | Bloomberg |
| Global Financial Crisis | 2008–2009 | S&P –57% | IMF WEO |
| COVID-19 | 2020–2021 | –34% in 23 days; V-recovery | S&P |
| Russia-Ukraine War | 2022–2023 | S&P –25%, EU energy crisis | ECB |
| Iran-Israel Conflict | 2024 | Gold ATH $2700+, oil +15% | Reuters |

Each dataset includes:
- **OHLCV** — Open, High, Low, Close, Volume
- **Technical** — MA20/50/200, RSI, MACD, rolling volatility
- **Macro** — Bond yields, Gold, Oil, VIX analog
- **War/Regime** — War intensity, Regime signal, GPR index, News sentiment,
  Economic uncertainty

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run full pipeline (generate data + train both models + evaluate)
python train.py

# Train with custom settings
python train.py --epochs 100 --seq_len 60 --d_model 256 --n_layers 6

# Train only LSTM
python train.py --model lstm --epochs 50

# Train only Transformer
python train.py --model transformer --epochs 50

# Run inference on a specific crisis event
python inference.py --model transformer --event RussiaUkraine_2022
python inference.py --model lstm --event COVID19_2020
python inference.py --model transformer --event HarshadMehta_1992_India
```

---

## Project Structure

```
war_market_predictor/
├── data/
│   ├── generate_datasets.py   ← 14 historically calibrated crisis datasets
│   ├── preprocessor.py        ← Normalization, windowing, train/val/test split
│   ├── raw/                   ← Generated CSV files (one per event + combined)
│   └── processed/             ← Numpy arrays + preprocessor pkl
│
├── models/
│   ├── lstm_model.py          ← Multi-layer LSTM with war gating + layer norm
│   └── transformer_model.py  ← Full Transformer with:
│                                 ∙ Multi-Head Attention + Gating
│                                 ∙ War Intensity Generator branch
│                                 ∙ Adaptive Fusion Layer
│                                 ∙ Regime Signal p(t) module
│
├── evaluation/
│   └── metrics.py             ← MAE, RMSE, R², AUC-ROC, Sharpe, Max DD,
│                                 per-event breakdown
│
├── checkpoints/
│   ├── lstm/best_model.json
│   └── transformer/best_model.json
│
├── outputs/
│   ├── lstm_results.json
│   ├── transformer_results.json
│   └── comparison_report.json
│
├── configs/config.yaml        ← All hyperparameters + event metadata
├── train.py                   ← Main training script
├── inference.py               ← Inference + per-event prediction
└── requirements.txt
```

---

## Model Details

### LSTM
- **Architecture**: Multi-layer LSTM (default: 128→64 hidden units)
- **War Gating**: Hidden state multiplied by `1 + 0.5 * war_intensity(t)`
- **Layer Norm**: Applied after each LSTM layer
- **Variational Dropout**: Between LSTM layers
- **Dual Head**: Regression (MSE) + Classification (BCE) joint loss
- **Optimizer**: Adam with weight decay (L2 regularization)
- **Early Stopping**: Based on validation combined loss

### Transformer
- **Architecture**: N-layer encoder (default: 4 layers, 8 heads, d_model=128)
- **Positional Encoding**: Sinusoidal (Vaswani et al., 2017)
- **Attention**: Multi-Head Self-Attention with learned gating
- **War Branch**: Separate `WarIntensityGenerator` MLP processes war features
- **Adaptive Fusion**: Cross-attention between market and war branches + gate
- **Regime Signal p(t)**: Learnable regime-conditioned output scaling
- **Activation**: GELU throughout FFN layers

---

## Key Novel Components

### War Intensity Generator
Processes the 5 war/regime features through a dedicated MLP to produce a
`d_model`-dimensional war context embedding at each time step. This is then
fused with the market encoder output.

### Adaptive Fusion Layer (Attention + Gating)
Cross-attention: market output **queries** the war embedding for relevant
war context. A learned gate then blends:
```
fused = gate * market_out + (1 - gate) * war_context
```

### Regime Signal p(t)
A learnable regime-conditioned scaling applied to the pooled output:
```
scale = 1 + 0.5 * sigmoid(W_regime * regime_scalar + b)
output = LayerNorm(pooled * scale)
```

---

## Extending with Real Data

To use real OHLCV + macro data, install:
```bash
pip install yfinance fredapi
```

Then modify `data/generate_datasets.py` to call `yfinance.download()` and
`fredapi.Fred()` instead of the synthetic generator. The `preprocessor.py`
pipeline works identically with real data.

---

## Evaluation Metrics

| Category | Metrics |
|----------|---------|
| Regression | MAE, RMSE, MAPE, R², Directional Accuracy |
| Classification | Accuracy, Precision, Recall, F1, AUC-ROC |
| Financial | Sharpe Ratio, Max Drawdown, Calmar Ratio |
| Per-Event | Accuracy + F1 broken down by each crisis event |

---

## References

- Vaswani et al. (2017) "Attention Is All You Need"
- Hochreiter & Schmidhuber (1997) "Long Short-Term Memory"
- Caldara & Iacoviello (2022) "Measuring Geopolitical Risk" (GPR Index)
- Baker, Bloom & Davis (2016) "Measuring Economic Policy Uncertainty"
- NBER Business Cycle Dating Committee
- IMF World Economic Outlook Database
- BSE (Bombay Stock Exchange) Historical Archives
- RBI Annual Reports 1992-1993
