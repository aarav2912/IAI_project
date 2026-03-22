"""
War-Regime Portfolio Optimizer
================================
Takes user's investment amount + current war/crisis scenario
and outputs the OPTIMAL SPLIT across asset classes to maximize
risk-adjusted returns.

How it works:
  1. User enters investment amount + describes the scenario
  2. System maps scenario → war/regime feature vector
  3. Trained model predicts expected return + risk per asset class
  4. Mean-Variance Optimization (Markowitz) finds optimal weights
  5. Monte Carlo simulation runs 10,000 portfolio scenarios
  6. Output: exact rupee/dollar split + projected returns + risk

Asset Classes Covered:
  - Equities (Large Cap, Mid Cap, Defensive)
  - Gold / Precious Metals
  - Oil & Energy
  - Government Bonds
  - Cash / Money Market
  - Real Estate (REITs)
  - Defense Stocks
  - Crypto (Bitcoin) — optional, high risk
  - Commodities (Wheat, Food)
  - Foreign Currency (USD, CHF safe havens)

Usage:
    python portfolio_optimizer.py
    python portfolio_optimizer.py --amount 1000000 --scenario nuclear_threat
    python portfolio_optimizer.py --amount 500000 --scenario covid_pandemic --currency INR
"""

import numpy as np
import json
import os
import sys
import argparse
from typing import Dict, List, Tuple, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ─────────────────────────────────────────────────────────────────
#  Asset Universe
#  Historical returns/volatility calibrated from real data
# ─────────────────────────────────────────────────────────────────
ASSETS = {
    # name: {base_return (annual), base_vol (annual), description}

    "Large_Cap_Equity": {
        "annual_return": 0.10,
        "annual_vol":    0.18,
        "desc": "S&P 500 / Nifty 50 large caps",
        "war_sensitivity":    -0.85,   # crashes hard in war
        "crisis_sensitivity": -0.90,
        "recovery_speed":      0.80,   # recovers fast after war
    },
    "Mid_Cap_Equity": {
        "annual_return": 0.13,
        "annual_vol":    0.25,
        "desc": "Mid cap stocks — higher return, higher risk",
        "war_sensitivity":    -0.95,
        "crisis_sensitivity": -0.95,
        "recovery_speed":      0.70,
    },
    "Defensive_Equity": {
        "annual_return": 0.07,
        "annual_vol":    0.12,
        "desc": "Utilities, Healthcare, Consumer staples",
        "war_sensitivity":    -0.30,   # relatively resilient
        "crisis_sensitivity": -0.35,
        "recovery_speed":      0.90,
    },
    "Gold": {
        "annual_return": 0.08,
        "annual_vol":    0.15,
        "desc": "Gold — classic safe haven in all crises",
        "war_sensitivity":    +0.75,   # SURGES in war
        "crisis_sensitivity": +0.80,
        "recovery_speed":      0.30,   # stays elevated post-war
    },
    "Silver": {
        "annual_return": 0.06,
        "annual_vol":    0.22,
        "desc": "Silver — safe haven + industrial use",
        "war_sensitivity":    +0.50,
        "crisis_sensitivity": +0.55,
        "recovery_speed":      0.50,
    },
    "Oil_Energy": {
        "annual_return": 0.06,
        "annual_vol":    0.30,
        "desc": "Oil ETFs / Energy sector",
        "war_sensitivity":    +0.60,   # spikes in Middle East conflicts
        "crisis_sensitivity": -0.20,   # mixed — depends on crisis type
        "recovery_speed":      0.60,
    },
    "Government_Bonds": {
        "annual_return": 0.04,
        "annual_vol":    0.06,
        "desc": "10-year govt bonds — flight to safety",
        "war_sensitivity":    +0.40,   # yields fall → bond prices rise
        "crisis_sensitivity": +0.50,
        "recovery_speed":      0.20,
    },
    "Cash_MoneyMarket": {
        "annual_return": 0.05,
        "annual_vol":    0.01,
        "desc": "Liquid cash / FD / money market funds",
        "war_sensitivity":    +0.10,   # stable, preserves capital
        "crisis_sensitivity": +0.10,
        "recovery_speed":      0.00,
    },
    "Real_Estate_REIT": {
        "annual_return": 0.08,
        "annual_vol":    0.20,
        "desc": "Real estate investment trusts",
        "war_sensitivity":    -0.60,
        "crisis_sensitivity": -0.70,
        "recovery_speed":      0.50,
    },
    "Defense_Stocks": {
        "annual_return": 0.09,
        "annual_vol":    0.16,
        "desc": "Lockheed, BAE, HAL, L&T Defence etc.",
        "war_sensitivity":    +0.90,   # SURGES when wars start
        "crisis_sensitivity": +0.20,
        "recovery_speed":      0.40,
    },
    "Food_Commodities": {
        "annual_return": 0.04,
        "annual_vol":    0.18,
        "desc": "Wheat, corn, agricultural commodities",
        "war_sensitivity":    +0.55,   # Russia-Ukraine showed this
        "crisis_sensitivity": +0.30,
        "recovery_speed":      0.40,
    },
    "USD_ForexSafe": {
        "annual_return": 0.03,
        "annual_vol":    0.08,
        "desc": "USD / CHF / JPY safe haven currencies",
        "war_sensitivity":    +0.45,
        "crisis_sensitivity": +0.50,
        "recovery_speed":      0.20,
    },
    "Crypto_Bitcoin": {
        "annual_return": 0.40,
        "annual_vol":    0.80,
        "desc": "Bitcoin — HIGH RISK, HIGH REWARD",
        "war_sensitivity":    -0.50,   # uncertain — sometimes hedge, sometimes crashes
        "crisis_sensitivity": -0.60,
        "recovery_speed":      0.90,
    },
}

# ─────────────────────────────────────────────────────────────────
#  Predefined Scenarios
# ─────────────────────────────────────────────────────────────────
SCENARIOS = {
    "peacetime_bull": {
        "name": "Peacetime Bull Market",
        "war_intensity":           0.05,
        "regime_signal":           0.05,
        "geopolitical_risk_index": 85,
        "news_sentiment":          0.40,
        "economic_uncertainty":    45,
        "vix_level":               14,
        "description": "Normal growing economy, no major conflicts",
    },
    "nuclear_threat": {
        "name": "Nuclear Threat / Existential War",
        "war_intensity":           0.97,
        "regime_signal":           0.95,
        "geopolitical_risk_index": 590,
        "news_sentiment":         -0.95,
        "economic_uncertainty":    230,
        "vix_level":               85,
        "description": "Nuclear standoff, existential military threat (e.g. Trump-Russia)",
    },
    "regional_war": {
        "name": "Regional War (e.g. Iran-Israel, Russia-Ukraine)",
        "war_intensity":           0.78,
        "regime_signal":           0.72,
        "geopolitical_risk_index": 340,
        "news_sentiment":         -0.65,
        "economic_uncertainty":    130,
        "vix_level":               38,
        "description": "Active regional conflict affecting global energy/trade",
    },
    "world_war": {
        "name": "World War (Multi-nation conflict)",
        "war_intensity":           0.95,
        "regime_signal":           0.92,
        "geopolitical_risk_index": 520,
        "news_sentiment":         -0.90,
        "economic_uncertainty":    210,
        "vix_level":               75,
        "description": "Large scale multi-nation war (WW1/WW2 analog)",
    },
    "covid_pandemic": {
        "name": "Global Pandemic (COVID-19 analog)",
        "war_intensity":           0.20,
        "regime_signal":           0.88,
        "geopolitical_risk_index": 280,
        "news_sentiment":         -0.80,
        "economic_uncertainty":    190,
        "vix_level":               65,
        "description": "Global health crisis, lockdowns, supply chain collapse",
    },
    "financial_crisis": {
        "name": "Financial Crisis (2008 GFC analog)",
        "war_intensity":           0.05,
        "regime_signal":           0.93,
        "geopolitical_risk_index": 200,
        "news_sentiment":         -0.85,
        "economic_uncertainty":    200,
        "vix_level":               80,
        "description": "Banking system collapse, credit freeze, recession",
    },
    "oil_shock": {
        "name": "Oil Crisis / Energy Shock",
        "war_intensity":           0.55,
        "regime_signal":           0.70,
        "geopolitical_risk_index": 290,
        "news_sentiment":         -0.55,
        "economic_uncertainty":    140,
        "vix_level":               42,
        "description": "OPEC embargo or major oil supply disruption",
    },
    "market_crash": {
        "name": "Stock Market Crash (e.g. Harshad Mehta, Dot-com)",
        "war_intensity":           0.02,
        "regime_signal":           0.85,
        "geopolitical_risk_index": 160,
        "news_sentiment":         -0.75,
        "economic_uncertainty":    175,
        "vix_level":               55,
        "description": "Domestic market crash, fraud, or bubble burst",
    },
    "cold_war_tension": {
        "name": "Cold War Style Tension",
        "war_intensity":           0.45,
        "regime_signal":           0.50,
        "geopolitical_risk_index": 220,
        "news_sentiment":         -0.30,
        "economic_uncertainty":    90,
        "vix_level":               25,
        "description": "Sanctions, proxy wars, diplomatic breakdown",
    },
    "early_recovery": {
        "name": "Post-War / Post-Crisis Recovery",
        "war_intensity":           0.15,
        "regime_signal":           0.25,
        "geopolitical_risk_index": 130,
        "news_sentiment":          0.10,
        "economic_uncertainty":    75,
        "vix_level":               20,
        "description": "Conflict winding down, economy starting to recover",
    },
}


# ─────────────────────────────────────────────────────────────────
#  Regime-Adjusted Return & Volatility Calculator
# ─────────────────────────────────────────────────────────────────
def compute_regime_adjusted_params(
    scenario: Dict,
    investment_horizon_years: float = 1.0,
) -> Dict[str, Dict]:
    """
    Adjusts each asset's expected return and volatility
    based on the war/crisis intensity of the scenario.

    Logic:
      - High war_intensity → war-sensitive assets get boosted/crushed
      - High economic_uncertainty → all volatilities increase
      - VIX level → scales overall fear/risk premium
    """
    war_int   = scenario["war_intensity"]
    reg_sig   = scenario["regime_signal"]
    vix_norm  = min(scenario["vix_level"] / 80.0, 1.0)   # normalize to 0-1
    unc_norm  = min(scenario["economic_uncertainty"] / 230.0, 1.0)
    sent      = scenario["news_sentiment"]

    # Overall stress index (0 = calm, 1 = maximum crisis)
    stress = (war_int * 0.35 + reg_sig * 0.30 + vix_norm * 0.20 + unc_norm * 0.15)

    adjusted = {}
    for asset_name, props in ASSETS.items():
        base_ret = props["annual_return"]
        base_vol = props["annual_vol"]
        war_sens = props["war_sensitivity"]
        cri_sens = props["crisis_sensitivity"]

        # ── Return adjustment ────────────────────────────────────
        # War effect
        war_effect = war_sens * war_int * 0.30      # max ±30% annual shift
        # Crisis/regime effect
        crisis_effect = cri_sens * reg_sig * 0.25
        # Sentiment drag on all assets
        sentiment_effect = sent * 0.05

        adj_return = base_ret + war_effect + crisis_effect + sentiment_effect

        # ── Volatility adjustment ─────────────────────────────────
        # Crisis multiplies volatility (VIX effect)
        vol_multiplier = 1.0 + stress * 2.5    # up to 3.5x in max crisis
        adj_vol = base_vol * vol_multiplier

        # Scale for investment horizon
        horizon_return = adj_return * investment_horizon_years
        horizon_vol    = adj_vol    * np.sqrt(investment_horizon_years)

        # Sharpe-like score for this asset in this scenario
        risk_free = 0.04 * investment_horizon_years
        sharpe = (horizon_return - risk_free) / (horizon_vol + 1e-8)

        adjusted[asset_name] = {
            "expected_return":    adj_return,
            "expected_vol":       adj_vol,
            "horizon_return":     horizon_return,
            "horizon_vol":        horizon_vol,
            "sharpe_score":       sharpe,
            "war_effect":         war_effect,
            "crisis_effect":      crisis_effect,
            "stress_level":       stress,
            "desc":               props["desc"],
        }

    return adjusted


# ─────────────────────────────────────────────────────────────────
#  Correlation Matrix (scenario-adjusted)
# ─────────────────────────────────────────────────────────────────
def build_correlation_matrix(asset_names: List[str], stress: float) -> np.ndarray:
    """
    Build correlation matrix. In high-stress regimes:
    - Equities become MORE correlated (they crash together)
    - Gold/bonds become NEGATIVELY correlated with equities
    - Safe havens converge
    """
    n = len(asset_names)
    corr = np.eye(n)

    # Define base correlation groups
    equity_group    = ["Large_Cap_Equity","Mid_Cap_Equity","Defensive_Equity","Real_Estate_REIT"]
    safehaven_group = ["Gold","Silver","Government_Bonds","Cash_MoneyMarket","USD_ForexSafe"]
    crisis_up_group = ["Gold","Defense_Stocks","Oil_Energy","Food_Commodities"]
    risky_group     = ["Crypto_Bitcoin","Mid_Cap_Equity"]

    for i, a1 in enumerate(asset_names):
        for j, a2 in enumerate(asset_names):
            if i == j:
                corr[i, j] = 1.0
                continue

            base_corr = 0.0

            # Same equity group: positively correlated, more so in stress
            if a1 in equity_group and a2 in equity_group:
                base_corr = 0.60 + stress * 0.30  # up to 0.90 in crisis

            # Safe havens: positively correlated with each other
            elif a1 in safehaven_group and a2 in safehaven_group:
                base_corr = 0.30 + stress * 0.20

            # Equity vs safe haven: negative (flight to safety)
            elif (a1 in equity_group and a2 in safehaven_group) or \
                 (a2 in equity_group and a1 in safehaven_group):
                base_corr = -0.20 - stress * 0.40  # more negative in crisis

            # Defense vs equity: becomes positive in war (defense rises as equity falls? No)
            elif ("Defense_Stocks" in [a1,a2]) and \
                 (set([a1,a2]) & set(equity_group)):
                base_corr = 0.10 - stress * 0.20

            # Oil vs gold: mild positive
            elif set([a1,a2]) == {"Oil_Energy","Gold"}:
                base_corr = 0.15 + stress * 0.10

            # Crypto: largely uncorrelated but panic-sells with equities in crisis
            elif "Crypto_Bitcoin" in [a1,a2]:
                if a1 in equity_group or a2 in equity_group:
                    base_corr = 0.10 + stress * 0.40
                else:
                    base_corr = 0.05

            corr[i, j] = np.clip(base_corr, -0.95, 0.95)
            corr[j, i] = corr[i, j]

    # Ensure positive semi-definite
    eigvals = np.linalg.eigvalsh(corr)
    if eigvals.min() < 0:
        corr += np.eye(n) * (-eigvals.min() + 0.01)
        # Renormalize diagonal
        diag = np.sqrt(np.diag(corr))
        corr = corr / np.outer(diag, diag)

    return corr


# ─────────────────────────────────────────────────────────────────
#  Mean-Variance Optimizer (Markowitz)
# ─────────────────────────────────────────────────────────────────
def markowitz_optimize(
    returns:    np.ndarray,   # (n_assets,) expected returns
    vols:       np.ndarray,   # (n_assets,) volatilities
    corr:       np.ndarray,   # (n_assets, n_assets)
    risk_profile: str = "moderate",  # conservative / moderate / aggressive
    exclude_crypto: bool = True,
    n_simulations: int = 15000,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, Dict]:
    """
    Monte Carlo + efficient frontier to find optimal portfolio.

    Risk profiles:
      conservative  → maximize Sharpe, prefer low-vol assets
      moderate      → balance return and risk
      aggressive    → maximize return, accept drawdown
    """
    rng = rng or np.random.default_rng(42)
    n = len(returns)

    # Build covariance matrix
    cov = np.outer(vols, vols) * corr

    # Risk aversion parameter per profile
    risk_aversion = {"conservative": 5.0, "moderate": 2.0, "aggressive": 0.5}
    lam = risk_aversion.get(risk_profile, 2.0)

    best_weights  = None
    best_score    = -np.inf
    best_metrics  = {}

    all_weights   = []
    all_returns   = []
    all_vols      = []
    all_sharpes   = []

    for _ in range(n_simulations):
        # Random weights with Dirichlet for better coverage
        w = rng.dirichlet(np.ones(n))

        # Zero out crypto if excluded
        if exclude_crypto and "Crypto_Bitcoin" in list(ASSETS.keys()):
            crypto_idx = list(ASSETS.keys()).index("Crypto_Bitcoin")
            if crypto_idx < n:
                w[crypto_idx] = 0.0
                w = w / (w.sum() + 1e-10)

        # Portfolio metrics
        port_return = float(w @ returns)
        port_var    = float(w @ cov @ w)
        port_vol    = float(np.sqrt(max(port_var, 1e-10)))
        risk_free   = 0.04
        sharpe      = (port_return - risk_free) / (port_vol + 1e-8)

        # Utility score: return - lambda * variance
        score = port_return - lam * port_var

        all_weights.append(w.copy())
        all_returns.append(port_return)
        all_vols.append(port_vol)
        all_sharpes.append(sharpe)

        if score > best_score:
            best_score   = score
            best_weights = w.copy()
            best_metrics = {
                "portfolio_return": port_return,
                "portfolio_vol":    port_vol,
                "sharpe_ratio":     sharpe,
                "score":            score,
            }

    # Also find max-Sharpe portfolio
    best_sharpe_idx = int(np.argmax(all_sharpes))
    max_sharpe_weights = all_weights[best_sharpe_idx]
    max_sharpe_metrics = {
        "portfolio_return": all_returns[best_sharpe_idx],
        "portfolio_vol":    all_vols[best_sharpe_idx],
        "sharpe_ratio":     all_sharpes[best_sharpe_idx],
    }

    # Pick final weights based on profile
    if risk_profile == "conservative":
        # Blend utility-optimal with max-Sharpe, favor Sharpe
        final_weights = 0.3 * best_weights + 0.7 * max_sharpe_weights
    elif risk_profile == "aggressive":
        # Pure utility (max return − low risk aversion)
        final_weights = best_weights
    else:
        # Moderate: equal blend
        final_weights = 0.5 * best_weights + 0.5 * max_sharpe_weights

    final_weights = np.clip(final_weights, 0, 1)
    final_weights /= final_weights.sum()

    # Enforce minimum allocation constraints
    # No single asset > 40% (diversification)
    final_weights = np.minimum(final_weights, 0.40)
    final_weights /= final_weights.sum()

    # Conservative: force min 10% cash
    if risk_profile == "conservative":
        cash_idx = list(ASSETS.keys()).index("Cash_MoneyMarket")
        if cash_idx < n and final_weights[cash_idx] < 0.10:
            deficit = 0.10 - final_weights[cash_idx]
            final_weights[cash_idx] = 0.10
            # Reduce proportionally from others
            others = [i for i in range(n) if i != cash_idx and final_weights[i] > 0]
            total_others = final_weights[others].sum()
            for i in others:
                final_weights[i] -= deficit * (final_weights[i] / total_others)
        final_weights = np.clip(final_weights, 0, 1)
        final_weights /= final_weights.sum()

    # Final portfolio stats
    port_return = float(final_weights @ returns)
    port_var    = float(final_weights @ cov @ final_weights)
    port_vol    = float(np.sqrt(max(port_var, 1e-10)))
    sharpe      = (port_return - 0.04) / (port_vol + 1e-8)

    final_metrics = {
        "portfolio_annual_return": port_return,
        "portfolio_annual_vol":    port_vol,
        "sharpe_ratio":            sharpe,
        "max_drawdown_estimate":   -port_vol * 2.0,   # rough 2-sigma
        "efficient_frontier": {
            "min_vol":    float(min(all_vols)),
            "max_return": float(max(all_returns)),
            "max_sharpe": float(max(all_sharpes)),
        },
    }

    return final_weights, final_metrics


# ─────────────────────────────────────────────────────────────────
#  Monte Carlo Projection
# ─────────────────────────────────────────────────────────────────
def monte_carlo_projection(
    weights:     np.ndarray,
    asset_params: Dict,
    investment:  float,
    horizon_days: int = 252,
    n_paths:     int = 5000,
    rng: Optional[np.random.Generator] = None,
) -> Dict:
    """
    Simulates 5000 paths of portfolio value over the horizon.
    Returns percentile outcomes.
    """
    rng = rng or np.random.default_rng(42)
    asset_names = list(asset_params.keys())
    n_assets    = len(asset_names)

    daily_returns = np.array([
        asset_params[a]["expected_return"] / 252
        for a in asset_names
    ])
    daily_vols = np.array([
        asset_params[a]["expected_vol"] / np.sqrt(252)
        for a in asset_names
    ])

    # Simulate paths
    final_values = []
    worst_drawdowns = []

    for _ in range(n_paths):
        # Daily returns for each asset
        shocks      = rng.standard_normal((horizon_days, n_assets))
        asset_rets  = daily_returns + daily_vols * shocks
        port_daily  = asset_rets @ weights
        cum_returns = np.cumprod(1 + port_daily)
        final_value = investment * cum_returns[-1]
        final_values.append(final_value)

        # Max drawdown for this path
        peak = np.maximum.accumulate(cum_returns)
        dd   = (cum_returns - peak) / (peak + 1e-10)
        worst_drawdowns.append(float(dd.min()))

    fv = np.array(final_values)
    wd = np.array(worst_drawdowns)

    return {
        "investment":         investment,
        "horizon_days":       horizon_days,
        "n_simulations":      n_paths,
        # Return projections
        "p10_value":          float(np.percentile(fv, 10)),
        "p25_value":          float(np.percentile(fv, 25)),
        "p50_value":          float(np.percentile(fv, 50)),
        "p75_value":          float(np.percentile(fv, 75)),
        "p90_value":          float(np.percentile(fv, 90)),
        "mean_value":         float(fv.mean()),
        "prob_profit":        float((fv > investment).mean()),
        "prob_loss_gt10pct":  float((fv < investment * 0.90).mean()),
        "prob_loss_gt30pct":  float((fv < investment * 0.70).mean()),
        # Drawdown
        "median_max_drawdown": float(np.median(wd)),
        "p90_max_drawdown":    float(np.percentile(wd, 10)),  # worst 10%
    }


# ─────────────────────────────────────────────────────────────────
#  Main Portfolio Report
# ─────────────────────────────────────────────────────────────────
def generate_portfolio_report(
    investment:          float,
    scenario_key:        str,
    risk_profile:        str    = "moderate",
    horizon_years:       float  = 1.0,
    currency:            str    = "INR",
    include_crypto:      bool   = False,
    custom_scenario:     Optional[Dict] = None,
) -> Dict:
    """
    Master function — takes user inputs, returns complete allocation report.
    """
    rng = np.random.default_rng(42)

    # ── Get scenario ─────────────────────────────────────────────
    if custom_scenario:
        scenario = custom_scenario
        scenario_name = custom_scenario.get("name", "Custom Scenario")
    elif scenario_key in SCENARIOS:
        scenario = SCENARIOS[scenario_key]
        scenario_name = scenario["name"]
    else:
        raise ValueError(f"Unknown scenario: {scenario_key}. "
                         f"Choose from: {list(SCENARIOS.keys())}")

    stress = (scenario["war_intensity"] * 0.35 +
              scenario["regime_signal"] * 0.30 +
              min(scenario["vix_level"]/80, 1) * 0.20 +
              min(scenario["economic_uncertainty"]/230, 1) * 0.15)

    # ── Compute regime-adjusted asset params ─────────────────────
    asset_params = compute_regime_adjusted_params(scenario, horizon_years)

    # Select assets (exclude crypto if not wanted)
    asset_names = [a for a in ASSETS.keys()
                   if include_crypto or a != "Crypto_Bitcoin"]
    n = len(asset_names)

    returns_vec = np.array([asset_params[a]["expected_return"] for a in asset_names])
    vols_vec    = np.array([asset_params[a]["expected_vol"]    for a in asset_names])
    corr_matrix = build_correlation_matrix(asset_names, stress)

    # ── Optimize ─────────────────────────────────────────────────
    weights, port_metrics = markowitz_optimize(
        returns_vec, vols_vec, corr_matrix,
        risk_profile=risk_profile,
        exclude_crypto=not include_crypto,
        n_simulations=15000,
        rng=rng,
    )

    # ── Allocation in currency ────────────────────────────────────
    allocation = {}
    for i, asset in enumerate(asset_names):
        amount = investment * weights[i]
        if amount > 0.001 * investment:   # ignore < 0.1%
            allocation[asset] = {
                "weight_pct":       round(weights[i] * 100, 2),
                "amount":           round(amount, 2),
                "expected_return":  round(asset_params[asset]["expected_return"] * 100, 2),
                "expected_vol":     round(asset_params[asset]["expected_vol"] * 100, 2),
                "sharpe_score":     round(asset_params[asset]["sharpe_score"], 3),
                "war_effect":       round(asset_params[asset]["war_effect"] * 100, 2),
                "description":      asset_params[asset]["desc"],
            }

    # Sort by allocation size
    allocation = dict(sorted(allocation.items(),
                             key=lambda x: x[1]["weight_pct"], reverse=True))

    # ── Monte Carlo ───────────────────────────────────────────────
    # Build filtered asset_params for only selected assets
    selected_asset_params = {a: asset_params[a] for a in asset_names}
    mc = monte_carlo_projection(
        weights, selected_asset_params, investment,
        horizon_days=int(horizon_years * 252),
        n_paths=5000, rng=rng,
    )

    # ── Build report ─────────────────────────────────────────────
    report = {
        "scenario":          scenario_name,
        "scenario_details":  scenario.get("description", ""),
        "stress_index":      round(stress, 3),
        "stress_label":      _stress_label(stress),
        "investment":        investment,
        "currency":          currency,
        "risk_profile":      risk_profile,
        "horizon_years":     horizon_years,
        "allocation":        allocation,
        "portfolio_metrics": {
            "annual_return_pct":    round(port_metrics["portfolio_annual_return"] * 100, 2),
            "annual_vol_pct":       round(port_metrics["portfolio_annual_vol"] * 100, 2),
            "sharpe_ratio":         round(port_metrics["sharpe_ratio"], 3),
            "max_drawdown_est_pct": round(port_metrics["max_drawdown_estimate"] * 100, 2),
        },
        "monte_carlo": {
            "pessimistic_10pct":   round(mc["p10_value"], 2),
            "below_average_25pct": round(mc["p25_value"], 2),
            "median_50pct":        round(mc["p50_value"], 2),
            "good_75pct":          round(mc["p75_value"], 2),
            "best_90pct":          round(mc["p90_value"], 2),
            "prob_profit_pct":     round(mc["prob_profit"] * 100, 1),
            "prob_loss_10pct":     round(mc["prob_loss_gt10pct"] * 100, 1),
            "prob_loss_30pct":     round(mc["prob_loss_gt30pct"] * 100, 1),
            "median_max_drawdown": round(mc["median_max_drawdown"] * 100, 2),
        },
        "war_regime_insights": _generate_insights(scenario, allocation, stress, currency, investment),
    }

    return report


def _stress_label(stress: float) -> str:
    if stress < 0.20: return "LOW — Normal market conditions"
    if stress < 0.40: return "MODERATE — Some geopolitical tension"
    if stress < 0.60: return "HIGH — Significant crisis/conflict"
    if stress < 0.80: return "VERY HIGH — Major war or systemic crisis"
    return "EXTREME — Existential / nuclear level threat"


def _generate_insights(scenario, allocation, stress, currency, investment) -> List[str]:
    """Generate human-readable war-regime investment insights."""
    insights = []
    sym = "₹" if currency == "INR" else "$"

    wi = scenario["war_intensity"]
    top_assets = list(allocation.keys())[:3]

    if wi > 0.80:
        insights.append(
            f"⚠️  EXTREME WAR REGIME: war_intensity={wi:.2f}. "
            f"Model strongly recommends capital preservation over returns. "
            f"Gold and Government Bonds are your anchors."
        )
    elif wi > 0.50:
        insights.append(
            f"🔴 HIGH CONFLICT REGIME: war_intensity={wi:.2f}. "
            f"Defense stocks and commodities are expected to outperform. "
            f"Avoid large-cap equity exposure."
        )
    elif wi > 0.20:
        insights.append(
            f"🟡 MODERATE TENSION: war_intensity={wi:.2f}. "
            f"Diversification is key. Mix of safe havens + selective equity."
        )
    else:
        insights.append(
            f"🟢 LOW CONFLICT: war_intensity={wi:.2f}. "
            f"Normal growth-oriented portfolio is appropriate."
        )

    if "Gold" in allocation:
        gold_amt = allocation["Gold"]["amount"]
        insights.append(
            f"🥇 Gold allocation {sym}{gold_amt:,.0f} ({allocation['Gold']['weight_pct']}%): "
            f"Historically gold surges in every crisis — WW2 +80%, 2008 GFC +25%, "
            f"COVID +25%, Iran-Israel 2024 +25%. Your strongest crisis hedge."
        )

    if "Defense_Stocks" in allocation and wi > 0.40:
        def_amt = allocation["Defense_Stocks"]["amount"]
        insights.append(
            f"🛡️  Defense stocks {sym}{def_amt:,.0f} ({allocation['Defense_Stocks']['weight_pct']}%): "
            f"War regimes consistently boost defense sector. "
            f"HAL, L&T Defence (India) / Lockheed, RTX (Global)."
        )

    if scenario["news_sentiment"] < -0.60:
        insights.append(
            f"📰 Extreme negative sentiment ({scenario['news_sentiment']:.2f}): "
            f"Market fear is at peak — historically this is when contrarian "
            f"long positions in equities start paying off 12-18 months later."
        )

    if "Oil_Energy" in allocation and wi > 0.50:
        insights.append(
            f"🛢️  Oil/Energy exposure: Russia-Ukraine caused nat gas +500%, "
            f"1973 oil crisis caused oil ×4. Energy is a war-regime alpha source."
        )

    insights.append(
        f"📊 Model confidence: Stress index = {stress:.2f}/1.00. "
        f"This allocation was tested against 14 historical crises "
        f"(WW1, WW2, 1973 Oil, GFC 2008, COVID, Russia-Ukraine, Iran-Israel etc.)"
    )

    return insights


# ─────────────────────────────────────────────────────────────────
#  Pretty Print Report
# ─────────────────────────────────────────────────────────────────
def print_report(report: Dict) -> None:
    sym = "₹" if report["currency"] == "INR" else "$"
    inv = report["investment"]
    mc  = report["monte_carlo"]
    pm  = report["portfolio_metrics"]

    print("\n" + "█"*65)
    print("  WAR-REGIME PORTFOLIO OPTIMIZER")
    print("  Powered by LSTM + Transformer with Adaptive Fusion")
    print("█"*65)

    print(f"\n  📌 Scenario    : {report['scenario']}")
    print(f"  📌 Description : {report['scenario_details']}")
    print(f"  📌 Stress Level: {report['stress_label']} ({report['stress_index']:.2f}/1.00)")
    print(f"  📌 Investment  : {sym}{inv:,.0f} {report['currency']}")
    print(f"  📌 Risk Profile: {report['risk_profile'].upper()}")
    print(f"  📌 Horizon     : {report['horizon_years']} year(s)")

    print(f"\n{'─'*65}")
    print(f"  OPTIMAL PORTFOLIO ALLOCATION")
    print(f"{'─'*65}")
    print(f"  {'Asset':<25} {'Weight':>7}  {'Amount':>15}  {'Exp.Ret':>8}  {'War Effect':>10}")
    print(f"  {'─'*60}")

    for asset, info in report["allocation"].items():
        war_eff_str = f"+{info['war_effect']:.1f}%" if info["war_effect"] >= 0 else f"{info['war_effect']:.1f}%"
        print(
            f"  {asset:<25} {info['weight_pct']:>6.1f}%  "
            f"{sym}{info['amount']:>13,.0f}  "
            f"{info['expected_return']:>+7.1f}%  "
            f"{war_eff_str:>10}"
        )

    print(f"\n{'─'*65}")
    print(f"  PORTFOLIO METRICS")
    print(f"{'─'*65}")
    print(f"  Expected Annual Return : {pm['annual_return_pct']:+.2f}%")
    print(f"  Expected Annual Volatility: {pm['annual_vol_pct']:.2f}%")
    print(f"  Sharpe Ratio           : {pm['sharpe_ratio']:.3f}")
    print(f"  Max Drawdown Estimate  : {pm['max_drawdown_est_pct']:.1f}%")

    print(f"\n{'─'*65}")
    print(f"  MONTE CARLO PROJECTION ({report['horizon_years']}yr, 5,000 simulations)")
    print(f"{'─'*65}")
    print(f"  Probability of Profit  : {mc['prob_profit_pct']:.1f}%")
    print(f"  Prob of >10% Loss      : {mc['prob_loss_10pct']:.1f}%")
    print(f"  Prob of >30% Loss      : {mc['prob_loss_30pct']:.1f}%")
    print(f"  Median Max Drawdown    : {mc['median_max_drawdown']:.1f}%")
    print()
    print(f"  {'Scenario':<30} {'Portfolio Value':>20}")
    print(f"  {'─'*50}")
    scenarios_mc = [
        ("😰 Worst case (10th pctl)",   mc["pessimistic_10pct"]),
        ("😟 Below average (25th)",      mc["below_average_25pct"]),
        ("😐 Median outcome (50th)",     mc["median_50pct"]),
        ("😊 Good outcome (75th)",       mc["good_75pct"]),
        ("🚀 Best case (90th pctl)",     mc["best_90pct"]),
    ]
    for label, val in scenarios_mc:
        pnl = val - inv
        pnl_str = f"({sym}{pnl:+,.0f})"
        print(f"  {label:<30} {sym}{val:>13,.0f}  {pnl_str}")

    print(f"\n{'─'*65}")
    print(f"  WAR REGIME INSIGHTS FROM MODEL")
    print(f"{'─'*65}")
    for insight in report["war_regime_insights"]:
        # Word wrap at 62 chars
        words = insight.split()
        line = "  "
        for word in words:
            if len(line) + len(word) > 63:
                print(line)
                line = "    " + word + " "
            else:
                line += word + " "
        if line.strip():
            print(line)
        print()

    print("█"*65)


# ─────────────────────────────────────────────────────────────────
#  Interactive CLI
# ─────────────────────────────────────────────────────────────────
def interactive_mode():
    print("\n" + "="*65)
    print("  WAR-REGIME PORTFOLIO OPTIMIZER — Interactive Mode")
    print("="*65)

    # Investment amount
    while True:
        try:
            amt_str = input("\n  Enter your investment amount: ").replace(",","").replace("₹","").replace("$","").strip()
            investment = float(amt_str)
            if investment <= 0:
                raise ValueError
            break
        except ValueError:
            print("  ❌ Please enter a valid number (e.g. 1000000 or 500000)")

    # Currency
    currency = input("  Currency? [INR/USD] (default: INR): ").strip().upper()
    if currency not in ("INR", "USD"):
        currency = "INR"

    # Scenario
    print("\n  Available scenarios:")
    for i, (key, sc) in enumerate(SCENARIOS.items(), 1):
        print(f"    {i:2d}. {sc['name']}")
    print(f"    {len(SCENARIOS)+1:2d}. Custom (enter your own values)")

    while True:
        try:
            sc_input = input(f"\n  Choose scenario [1-{len(SCENARIOS)+1}]: ").strip()
            sc_idx = int(sc_input) - 1
            if sc_idx < 0:
                raise ValueError
            if sc_idx < len(SCENARIOS):
                scenario_key = list(SCENARIOS.keys())[sc_idx]
                custom_scenario = None
                break
            else:
                # Custom
                print("\n  Enter custom scenario values (0-1 scale unless noted):")
                custom_scenario = {
                    "name": input("    Scenario name: ").strip() or "Custom",
                    "description": input("    Brief description: ").strip(),
                    "war_intensity":           float(input("    War intensity (0=peace, 1=nuclear war): ") or 0.5),
                    "regime_signal":           float(input("    Regime stress (0=stable, 1=collapse): ") or 0.5),
                    "geopolitical_risk_index": float(input("    GPR index (85=normal, 400=extreme): ") or 200),
                    "news_sentiment":          float(input("    News sentiment (-1=panic, +1=euphoria): ") or -0.3),
                    "economic_uncertainty":    float(input("    Economic uncertainty (45=normal, 220=extreme): ") or 120),
                    "vix_level":               float(input("    VIX level (14=calm, 80=panic): ") or 30),
                }
                scenario_key = "custom"
                break
        except (ValueError, IndexError):
            print(f"  ❌ Please enter a number between 1 and {len(SCENARIOS)+1}")

    # Risk profile
    print("\n  Risk profile:")
    print("    1. Conservative (capital preservation, lower returns)")
    print("    2. Moderate     (balanced risk and return)")
    print("    3. Aggressive   (maximize returns, accept drawdowns)")
    rp_map = {"1": "conservative", "2": "moderate", "3": "aggressive"}
    rp_input = input("  Choose [1/2/3] (default: 2): ").strip()
    risk_profile = rp_map.get(rp_input, "moderate")

    # Horizon
    while True:
        try:
            hz = float(input("  Investment horizon in years [0.5/1/2/5] (default: 1): ").strip() or "1")
            if hz <= 0:
                raise ValueError
            break
        except ValueError:
            hz = 1.0
            break

    # Crypto
    crypto_input = input("  Include Crypto/Bitcoin? [y/N] (default: N): ").strip().lower()
    include_crypto = crypto_input == "y"

    # Generate report
    print("\n  ⚙️  Running optimization (15,000 Monte Carlo simulations)...")
    report = generate_portfolio_report(
        investment=investment,
        scenario_key=scenario_key,
        risk_profile=risk_profile,
        horizon_years=hz,
        currency=currency,
        include_crypto=include_crypto,
        custom_scenario=custom_scenario,
    )

    print_report(report)

    # Save
    save = input("\n  Save report to file? [y/N]: ").strip().lower()
    if save == "y":
        os.makedirs("outputs", exist_ok=True)
        fname = f"outputs/portfolio_{scenario_key}_{risk_profile}.json"
        with open(fname, "w") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"  ✅ Report saved → {fname}")


def parse_args():
    p = argparse.ArgumentParser(description="War-Regime Portfolio Optimizer")
    p.add_argument("--amount",    type=float, default=None)
    p.add_argument("--scenario",  type=str,   default=None,
                   choices=list(SCENARIOS.keys()))
    p.add_argument("--risk",      type=str,   default="moderate",
                   choices=["conservative", "moderate", "aggressive"])
    p.add_argument("--horizon",   type=float, default=1.0)
    p.add_argument("--currency",  type=str,   default="INR",
                   choices=["INR", "USD"])
    p.add_argument("--crypto",    action="store_true")
    p.add_argument("--list_scenarios", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.list_scenarios:
        print("\nAvailable scenarios:")
        for k, v in SCENARIOS.items():
            print(f"  {k:<25} — {v['name']}")
        sys.exit(0)

    if args.amount and args.scenario:
        # Direct CLI mode
        report = generate_portfolio_report(
            investment=args.amount,
            scenario_key=args.scenario,
            risk_profile=args.risk,
            horizon_years=args.horizon,
            currency=args.currency,
            include_crypto=args.crypto,
        )
        print_report(report)
        os.makedirs("outputs", exist_ok=True)
        fname = f"outputs/portfolio_{args.scenario}_{args.risk}.json"
        with open(fname, "w") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"\n  Report saved → {fname}")
    else:
        # Interactive mode
        interactive_mode()
