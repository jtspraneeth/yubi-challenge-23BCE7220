"""Markov regime-switching correlated multi-asset market simulator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal
import numpy as np

from yubi_pms.domain.models import AssetClass, AssetSpec, MarketRegime

ScenarioType = Literal["normal", "crash", "stagflation", "credit_crisis"]


@dataclass(frozen=True)
class SimulatedMarketData:
    """Simulated daily price and return history (warmup + evaluation horizon)."""

    tickers: List[str]
    prices: np.ndarray  # shape: (total_days, n_assets)
    returns: np.ndarray  # shape: (total_days, n_assets)
    regimes: List[MarketRegime]
    warmup_days: int
    eval_days: int


class MarketSimulator:
    """Generates correlated multi-asset price paths under regime switching & stress shocks."""

    def __init__(self, assets: List[AssetSpec], seed: int = 42) -> None:
        self.assets = assets
        self.tickers = [a.ticker for a in assets]
        self.n_assets = len(assets)
        self.rng = np.random.default_rng(seed)
        self._corr = self._build_correlation_matrix()

    def _build_correlation_matrix(self) -> np.ndarray:
        """Construct a positive-definite structural cross-asset correlation matrix."""
        n = self.n_assets
        corr = np.eye(n, dtype=np.float64)

        def group_of(ac: AssetClass) -> str:
            if ac == AssetClass.CASH_LIQUID:
                return "cash"
            if ac in (AssetClass.SOVEREIGN_BOND, AssetClass.IG_CORP_BOND):
                return "bond"
            if ac == AssetClass.HY_CORP_BOND:
                return "hy"
            if ac in (AssetClass.EQUITY_LARGE, AssetClass.EQUITY_SMALL_MID, AssetClass.EQUITY_GLOBAL):
                return "eq"
            if ac == AssetClass.REAL_ESTATE:
                return "reit"
            return "gold"

        groups = [group_of(a.asset_class) for a in self.assets]
        pair_corr = {
            ("bond", "bond"): 0.72,
            ("eq", "eq"): 0.78,
            ("bond", "eq"): -0.18,
            ("bond", "hy"): 0.32,
            ("eq", "hy"): 0.58,
            ("eq", "reit"): 0.62,
            ("bond", "reit"): 0.15,
            ("eq", "gold"): -0.05,
            ("bond", "gold"): 0.22,
            ("cash", "bond"): 0.10,
        }

        for i in range(n):
            for j in range(i + 1, n):
                gi, gj = groups[i], groups[j]
                if gi == gj and gi not in ("cash", "gold", "reit"):
                    c = pair_corr.get((gi, gj), 0.70)
                else:
                    c = pair_corr.get((gi, gj), pair_corr.get((gj, gi), 0.05))
                corr[i, j] = corr[j, i] = c

        # Ensure strict positive definiteness
        eigvals, eigvecs = np.linalg.eigh(corr)
        eigvals = np.maximum(eigvals, 1e-4)
        corr = eigvecs @ np.diag(eigvals) @ eigvecs.T
        d = np.sqrt(np.diag(corr))
        corr = corr / np.outer(d, d)
        np.fill_diagonal(corr, 1.0)
        return corr

    def simulate(
        self,
        eval_days: int = 504,
        warmup_days: int = 60,
        scenario: ScenarioType = "normal",
    ) -> SimulatedMarketData:
        """Simulate `warmup_days + eval_days` trading days of prices and returns."""
        total_days = warmup_days + eval_days
        dt = 1.0 / 252.0

        base_mu = np.array([a.base_annual_return for a in self.assets], dtype=np.float64)
        base_vol = np.array([a.base_annual_vol for a in self.assets], dtype=np.float64)
        is_equity = np.array(
            [
                a.asset_class
                in (
                    AssetClass.EQUITY_LARGE,
                    AssetClass.EQUITY_SMALL_MID,
                    AssetClass.EQUITY_GLOBAL,
                    AssetClass.REAL_ESTATE,
                )
                for a in self.assets
            ]
        )
        is_hy = np.array([a.asset_class == AssetClass.HY_CORP_BOND for a in self.assets])
        is_bond = np.array(
            [a.asset_class in (AssetClass.SOVEREIGN_BOND, AssetClass.IG_CORP_BOND) for a in self.assets]
        )

        chol = np.linalg.cholesky(self._corr)
        prices = np.zeros((total_days + 1, self.n_assets), dtype=np.float64)
        prices[0] = 100.0
        returns = np.zeros((total_days, self.n_assets), dtype=np.float64)
        regimes: List[MarketRegime] = []

        regime = MarketRegime.NORMAL
        # Markov transition probabilities
        trans = {
            MarketRegime.LOW_VOL_BULL: [0.94, 0.05, 0.01, 0.00],
            MarketRegime.NORMAL: [0.04, 0.91, 0.045, 0.005],
            MarketRegime.ELEVATED_VOL: [0.01, 0.08, 0.87, 0.04],
            MarketRegime.CRISIS_STRESS: [0.00, 0.05, 0.20, 0.75],
        }
        regime_list = [
            MarketRegime.LOW_VOL_BULL,
            MarketRegime.NORMAL,
            MarketRegime.ELEVATED_VOL,
            MarketRegime.CRISIS_STRESS,
        ]

        for t in range(total_days):
            if t < warmup_days:
                regime = MarketRegime.NORMAL
            else:
                eval_t = t - warmup_days
                # Inject deterministic stress windows for adversarial scenarios
                if scenario == "crash" and 180 <= eval_t < 215:
                    regime = MarketRegime.CRISIS_STRESS
                elif scenario == "stagflation" and 140 <= eval_t < 230:
                    regime = MarketRegime.ELEVATED_VOL
                elif scenario == "credit_crisis" and 200 <= eval_t < 250:
                    regime = MarketRegime.CRISIS_STRESS
                else:
                    regime_idx = int(self.rng.choice(len(regime_list), p=trans[regime]))
                    regime = regime_list[regime_idx]

            regimes.append(regime)

            vol_mult = {
                MarketRegime.LOW_VOL_BULL: 0.80,
                MarketRegime.NORMAL: 1.00,
                MarketRegime.ELEVATED_VOL: 1.55,
                MarketRegime.CRISIS_STRESS: 2.35,
            }[regime]

            mu_t = base_mu.copy()
            if regime == MarketRegime.LOW_VOL_BULL:
                mu_t[is_equity] *= 1.25
            elif regime == MarketRegime.ELEVATED_VOL:
                mu_t[is_equity] -= 0.06
                mu_t[is_hy] -= 0.05
            elif regime == MarketRegime.CRISIS_STRESS:
                mu_t[is_equity] -= 0.28
                mu_t[is_hy] -= 0.22
                mu_t[is_bond] += 0.03

            # Scenario-specific structural shocks
            if t >= warmup_days:
                eval_t = t - warmup_days
                if scenario == "stagflation" and 140 <= eval_t < 230:
                    mu_t[is_bond] -= 0.14
                    mu_t[is_equity] -= 0.12
                elif scenario == "credit_crisis" and 200 <= eval_t < 250:
                    mu_t[is_hy] -= 0.35
                    mu_t[is_bond] -= 0.04

            sigma_t = base_vol * vol_mult
            z = chol @ self.rng.standard_normal(self.n_assets)
            jump = np.zeros(self.n_assets)
            if regime == MarketRegime.CRISIS_STRESS and self.rng.random() < 0.08:
                jump[is_equity] = -0.025 * self.rng.uniform(0.5, 1.5)
                jump[is_hy] = -0.018 * self.rng.uniform(0.5, 1.5)

            log_ret = (mu_t - 0.5 * sigma_t**2) * dt + sigma_t * np.sqrt(dt) * z + jump
            r = np.exp(log_ret) - 1.0
            returns[t] = r
            prices[t + 1] = prices[t] * (1.0 + r)

        return SimulatedMarketData(
            tickers=self.tickers,
            prices=prices[1:],  # prices[t] corresponds to close of day t
            returns=returns,
            regimes=regimes,
            warmup_days=warmup_days,
            eval_days=eval_days,
        )
