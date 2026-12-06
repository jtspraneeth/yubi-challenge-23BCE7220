"""MarketSignalAgent: causal return, covariance, and regime estimation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List
import numpy as np

from yubi_pms.domain.models import AssetSpec, MarketRegime


@dataclass(frozen=True)
class MarketSignal:
    """Causal market view produced by MarketSignalAgent at step t."""

    day: int
    regime: MarketRegime
    expected_annual_returns: np.ndarray  # shape: (n_assets,)
    annual_cov: np.ndarray  # shape: (n_assets, n_assets)
    annual_vols: np.ndarray  # shape: (n_assets,)


class MarketSignalAgent:
    """Estimates causal expected returns, shrinkage covariance, and market regime."""

    def __init__(self, assets: List[AssetSpec], lookback: int = 60, shrinkage: float = 0.25) -> None:
        self.assets = assets
        self.n_assets = len(assets)
        self.lookback = lookback
        self.shrinkage = shrinkage
        self._prior_mu = np.array([a.base_annual_return for a in assets], dtype=np.float64)
        self._prior_vol = np.array([a.base_annual_vol for a in assets], dtype=np.float64)

    def observe(self, day: int, causal_returns: np.ndarray) -> MarketSignal:
        """
        Compute causal market signals using ONLY returns up to and including `day`.
        `causal_returns` has shape (t_len, n_assets).
        """
        window = causal_returns[-self.lookback :]
        if len(window) < 10:
            cov = np.diag(self._prior_vol**2)
            return MarketSignal(
                day=day,
                regime=MarketRegime.NORMAL,
                expected_annual_returns=self._prior_mu.copy(),
                annual_cov=cov,
                annual_vols=self._prior_vol.copy(),
            )

        # Exponentially weighted covariance (half-life ~ 20 trading days)
        n_obs = len(window)
        decay = np.exp(-np.arange(n_obs - 1, -1, -1) / 20.0)
        weights = decay / decay.sum()

        sample_mean_daily = (weights[:, None] * window).sum(axis=0)
        centered = window - sample_mean_daily
        sample_cov_daily = (centered * weights[:, None]).T @ centered
        sample_cov_annual = sample_cov_daily * 252.0

        # Shrinkage toward diagonal prior covariance for numerical stability
        diag_target = np.diag(np.maximum(np.diag(sample_cov_annual), 1e-6))
        cov = (1.0 - self.shrinkage) * sample_cov_annual + self.shrinkage * diag_target
        cov = 0.5 * (cov + cov.T) + 1e-7 * np.eye(self.n_assets)

        annual_vols = np.sqrt(np.maximum(np.diag(cov), 1e-8))

        # Shrinkage expected return: blend long-run structural prior with causal EWMA signal
        ewma_annual = sample_mean_daily * 252.0
        mu_hat = 0.75 * self._prior_mu + 0.25 * np.clip(ewma_annual, -0.35, 0.35)

        # Causal regime detection via cross-asset volatility ratio
        vol_ratio = float(np.median(annual_vols / np.maximum(self._prior_vol, 1e-4)))
        if vol_ratio >= 1.85:
            regime = MarketRegime.CRISIS_STRESS
        elif vol_ratio >= 1.30:
            regime = MarketRegime.ELEVATED_VOL
        elif vol_ratio <= 0.88 and float(np.mean(ewma_annual)) > float(np.mean(self._prior_mu)):
            regime = MarketRegime.LOW_VOL_BULL
        else:
            regime = MarketRegime.NORMAL

        return MarketSignal(
            day=day,
            regime=regime,
            expected_annual_returns=mu_hat,
            annual_cov=cov,
            annual_vols=annual_vols,
        )
