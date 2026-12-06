"""AllocationAgent: risk-aware mean-variance + turnover-penalized portfolio optimizer."""

from __future__ import annotations

from typing import List
import numpy as np

from yubi_pms.agents.market_signal import MarketSignal
from yubi_pms.domain.models import AssetSpec, ClientProfile, MarketRegime


def _project_simplex_bounded(v: np.ndarray, target_sum: float, upper: np.ndarray) -> np.ndarray:
    """Project vector `v` onto {0 <= w <= upper, sum(w) == target_sum} via bisection."""
    if target_sum <= 0.0:
        return np.zeros_like(v)
    cap_sum = float(upper.sum())
    if cap_sum <= target_sum + 1e-12:
        return upper * (target_sum / max(cap_sum, 1e-12))

    lo = float(np.min(v - upper)) - 1.0
    hi = float(np.max(v)) + 1.0
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        w = np.clip(v - mid, 0.0, upper)
        if w.sum() > target_sum:
            lo = mid
        else:
            hi = mid
    w = np.clip(v - 0.5 * (lo + hi), 0.0, upper)
    s = float(w.sum())
    if s > 1e-12:
        w *= target_sum / s
    return w


class AllocationAgent:
    """Generates unconstrained/box-bounded target asset weights for each client."""

    def __init__(self, assets: List[AssetSpec], n_iters: int = 12, lr: float = 0.22) -> None:
        self.assets = assets
        self.n_assets = len(assets)
        self.n_iters = n_iters
        self.lr = lr

    def propose_weights(
        self,
        client: ClientProfile,
        current_asset_weights: np.ndarray,
        signal: MarketSignal,
    ) -> np.ndarray:
        """
        Optimize: max_w  mu^T w - 0.5 * lambda_eff * w^T Sigma w - gamma * ||w - w_prev||^2
        subject to 0 <= w_i <= max_single_asset_weight and sum(w) == 1 - min_cash_weight.
        """
        m = client.mandate
        investable_budget = max(0.0, 1.0 - min(0.50, m.min_cash_weight + 0.0025))

        # Regime-adaptive risk aversion multiplier
        regime_mult = {
            MarketRegime.LOW_VOL_BULL: 0.90,
            MarketRegime.NORMAL: 1.00,
            MarketRegime.ELEVATED_VOL: 1.45,
            MarketRegime.CRISIS_STRESS: 2.25,
        }[signal.regime]
        lam = client.risk_aversion * regime_mult
        turnover_penalty = 0.04

        eff_single_cap = max(0.05, m.max_single_asset_weight - 0.0015)
        upper = np.full(self.n_assets, eff_single_cap, dtype=np.float64)
        # Pre-mask restricted / ineligible assets so optimizer explores feasible space
        for idx, asset in enumerate(self.assets):
            if (
                asset.ticker in m.restricted_tickers
                or asset.risk_rating > m.max_allowed_risk_rating
                or asset.esg_score < m.min_esg_score
            ):
                upper[idx] = 0.0

        w = current_asset_weights.copy()
        if w.sum() <= 1e-9:
            w = _project_simplex_bounded(np.ones(self.n_assets), investable_budget, upper)
        else:
            w = _project_simplex_bounded(w, investable_budget, upper)

        mu = signal.expected_annual_returns
        cov = signal.annual_cov

        for _ in range(self.n_iters):
            grad = mu - lam * (cov @ w) - 2.0 * turnover_penalty * (w - current_asset_weights)
            w = _project_simplex_bounded(w + self.lr * grad, investable_budget, upper)

        return w
