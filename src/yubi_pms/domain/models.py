"""Core domain models, mandates, and accounting structures for Yubi PMS."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, FrozenSet, List, Optional


class AssetClass(str, Enum):
    """Broad asset classes used for mandate and suitability rules."""

    CASH_LIQUID = "CASH_LIQUID"
    SOVEREIGN_BOND = "SOVEREIGN_BOND"
    IG_CORP_BOND = "IG_CORP_BOND"
    HY_CORP_BOND = "HY_CORP_BOND"
    EQUITY_LARGE = "EQUITY_LARGE"
    EQUITY_SMALL_MID = "EQUITY_SMALL_MID"
    EQUITY_GLOBAL = "EQUITY_GLOBAL"
    REAL_ESTATE = "REAL_ESTATE"
    COMMODITY_GOLD = "COMMODITY_GOLD"


class RiskTier(str, Enum):
    """Client suitability risk tiers ordered from lowest to highest risk."""

    CONSERVATIVE = "CONSERVATIVE"
    MODERATE = "MODERATE"
    BALANCED = "BALANCED"
    GROWTH = "GROWTH"
    AGGRESSIVE = "AGGRESSIVE"


class MarketRegime(str, Enum):
    """Observable causal market regimes inferred by the MarketSignalAgent."""

    LOW_VOL_BULL = "LOW_VOL_BULL"
    NORMAL = "NORMAL"
    ELEVATED_VOL = "ELEVATED_VOL"
    CRISIS_STRESS = "CRISIS_STRESS"


@dataclass(frozen=True)
class AssetSpec:
    """Static metadata and structural risk parameters for a tradable instrument."""

    ticker: str
    name: str
    asset_class: AssetClass
    risk_rating: int  # 1 (safest, e.g. T-Bills) to 5 (highest risk, e.g. Small-Cap / HY)
    base_annual_return: float
    base_annual_vol: float
    esg_score: float  # 0-100; higher is more sustainable
    liquidity_tier: int  # 1 (most liquid) to 3 (less liquid)
    transaction_cost_bps: float  # one-way slippage + brokerage in bps


@dataclass(frozen=True)
class MandateConstraints:
    """Hard compliance and suitability boundaries for a client account."""

    max_single_asset_weight: float
    min_cash_weight: float
    max_equity_weight: float
    min_fixed_income_weight: float
    max_hy_credit_weight: float
    max_annualized_vol: float
    max_drawdown_limit: float
    max_allowed_risk_rating: int
    min_esg_score: float = 0.0
    restricted_tickers: FrozenSet[str] = field(default_factory=frozenset)
    max_daily_turnover: float = 0.35


@dataclass(frozen=True)
class ClientProfile:
    """Immutable client profile and investment mandate."""

    client_id: str
    name: str
    risk_tier: RiskTier
    initial_capital: float
    risk_aversion: float  # Mean-variance lambda
    rebalance_frequency_days: int
    mandate: MandateConstraints


@dataclass
class PortfolioState:
    """Mutable point-in-time holdings and performance state for a client account."""

    client_id: str
    cash: float
    holdings: Dict[str, float]  # ticker -> units held
    nav: float
    peak_nav: float
    current_drawdown: float
    total_transaction_costs: float = 0.0
    total_turnover: float = 0.0
    executed_batch_keys: set[str] = field(default_factory=set)

    def asset_weights(self, prices: Dict[str, float]) -> Dict[str, float]:
        """Compute current portfolio weights across held tickers."""
        if self.nav <= 0.0:
            return {t: 0.0 for t in prices}
        return {t: (self.holdings.get(t, 0.0) * prices[t]) / self.nav for t in prices}

    def cash_weight(self) -> float:
        """Return fraction of NAV currently held in cash."""
        if self.nav <= 0.0:
            return 1.0
        return self.cash / self.nav


@dataclass(frozen=True)
class TradeOrder:
    """A single proposed or executed rebalance order."""

    client_id: str
    day: int
    ticker: str
    delta_units: float  # positive = buy, negative = sell
    price: float
    notional: float
    estimated_cost: float


@dataclass(frozen=True)
class ComplianceAuditRecord:
    """Immutable audit log entry produced by ComplianceGuardianAgent."""

    day: int
    client_id: str
    was_repaired: bool
    circuit_breaker_triggered: bool
    violations_detected: List[str]
    ex_ante_vol_before: float
    ex_ante_vol_after: float
    approved: bool


@dataclass
class ClientPerformanceSummary:
    """End-of-horizon quantitative summary for one client account."""

    client_id: str
    risk_tier: RiskTier
    initial_nav: float
    final_nav: float
    total_return_pct: float
    annualized_return_pct: float
    annualized_vol_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown_pct: float
    avg_daily_turnover_pct: float
    total_costs: float
    compliance_breaches: int
    unsuitable_trades: int
    repairs_applied: int
    circuit_breaker_days: int


@dataclass
class SimulationReport:
    """Aggregate report across all 50 client accounts over the simulation horizon."""

    scenario: str
    num_clients: int
    num_days: int
    seed: int
    total_aum_initial: float
    total_aum_final: float
    total_compliance_breaches: int
    total_unsuitable_trades: int
    total_accounting_errors: int
    total_repairs_applied: int
    total_circuit_breaker_events: int
    mean_sharpe: float
    median_sharpe: float
    worst_max_drawdown_pct: float
    step_latency_p50_ms: float
    step_latency_p95_ms: float
    step_latency_p99_ms: float
    total_runtime_sec: float
    client_summaries: List[ClientPerformanceSummary]
    audit_sample: Optional[List[ComplianceAuditRecord]] = None
