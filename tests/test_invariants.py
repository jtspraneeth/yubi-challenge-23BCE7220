"""Automated unit, edge-case, and invariant verification suite for Yubi PMS."""

from __future__ import annotations

import numpy as np
import pytest

from yubi_pms.agents.compliance import ComplianceGuardianAgent
from yubi_pms.agents.execution import ExecutionAgent
from yubi_pms.agents.market_signal import MarketSignalAgent
from yubi_pms.domain.models import PortfolioState, RiskTier
from yubi_pms.domain.universe import ASSET_UNIVERSE, generate_client_accounts
from yubi_pms.engine.orchestrator import PortfolioOrchestrator
from yubi_pms.market.simulator import MarketSimulator


def test_50_client_universe_generation() -> None:
    clients = generate_client_accounts(num_clients=50, seed=42)
    assert len(clients) == 50
    tiers = {c.risk_tier for c in clients}
    assert tiers == {
        RiskTier.CONSERVATIVE,
        RiskTier.MODERATE,
        RiskTier.BALANCED,
        RiskTier.GROWTH,
        RiskTier.AGGRESSIVE,
    }
    assert len({c.client_id for c in clients}) == 50


def test_adversarial_malicious_weights_repaired_to_zero_breaches() -> None:
    """Even NaN/Inf/short/over-concentrated/restricted proposals must be repaired safely."""
    clients = generate_client_accounts(num_clients=10, seed=7)
    conservative = next(c for c in clients if c.risk_tier == RiskTier.CONSERVATIVE)
    guardian = ComplianceGuardianAgent(ASSET_UNIVERSE)
    cov = np.diag([a.base_annual_vol**2 for a in ASSET_UNIVERSE])

    state = PortfolioState(
        client_id=conservative.client_id,
        cash=conservative.initial_capital,
        holdings={a.ticker: 0.0 for a in ASSET_UNIVERSE},
        nav=conservative.initial_capital,
        peak_nav=conservative.initial_capital,
        current_drawdown=0.0,
    )

    # Adversarial proposal: NaN, negative short, and 200% in high-risk small-cap
    bad_w = np.zeros(len(ASSET_UNIVERSE))
    bad_w[0] = np.nan
    bad_w[1] = -0.50
    bad_w[8] = 2.00  # EQ_MIDSMALL (risk_rating=5, prohibited for CONSERVATIVE)

    approved, record = guardian.enforce(
        day=10,
        client=conservative,
        state=state,
        proposed_weights=bad_w,
        annual_cov=cov,
    )
    assert record.was_repaired is True
    assert record.approved is True
    post_violations, _ = guardian.audit_weights(conservative, approved, cov)
    assert post_violations == []


def test_drawdown_circuit_breaker_triggers_derisking() -> None:
    clients = generate_client_accounts(num_clients=5, seed=9)
    balanced = next(c for c in clients if c.risk_tier == RiskTier.BALANCED)
    guardian = ComplianceGuardianAgent(ASSET_UNIVERSE)
    cov = np.diag([a.base_annual_vol**2 for a in ASSET_UNIVERSE])

    # Simulate drawdown at 90% of max_drawdown_limit
    dd = 0.90 * balanced.mandate.max_drawdown_limit
    state = PortfolioState(
        client_id=balanced.client_id,
        cash=balanced.initial_capital * (1.0 - dd),
        holdings={a.ticker: 0.0 for a in ASSET_UNIVERSE},
        nav=balanced.initial_capital * (1.0 - dd),
        peak_nav=balanced.initial_capital,
        current_drawdown=dd,
    )

    eq_idx = next(i for i, a in enumerate(ASSET_UNIVERSE) if a.ticker == "EQ_LARGE")
    tbill_idx = next(i for i, a in enumerate(ASSET_UNIVERSE) if a.ticker == "TBILL_91D")
    proposed = np.zeros(len(ASSET_UNIVERSE))
    proposed[eq_idx] = 0.50
    proposed[tbill_idx] = 0.45

    approved, record = guardian.enforce(
        day=50, client=balanced, state=state, proposed_weights=proposed, annual_cov=cov
    )
    assert record.circuit_breaker_triggered is True
    assert record.approved is True
    assert approved[eq_idx] < 0.25  # Equity sharply de-risked


def test_execution_idempotency_zero_double_allocation() -> None:
    clients = generate_client_accounts(num_clients=1, seed=1)
    client = clients[0]
    executor = ExecutionAgent(ASSET_UNIVERSE)
    prices = np.full(len(ASSET_UNIVERSE), 100.0)

    state = PortfolioState(
        client_id=client.client_id,
        cash=client.initial_capital,
        holdings={a.ticker: 0.0 for a in ASSET_UNIVERSE},
        nav=client.initial_capital,
        peak_nav=client.initial_capital,
        current_drawdown=0.0,
    )
    target = np.zeros(len(ASSET_UNIVERSE))
    target[0] = 0.30
    target[1] = 0.30

    orders_1, cost_1 = executor.execute_rebalance(0, client, state, target, prices)
    cash_after_1 = state.cash
    holdings_after_1 = dict(state.holdings)

    # Replay exact same batch -> must be a no-op
    orders_2, cost_2 = executor.execute_rebalance(0, client, state, target, prices)
    assert len(orders_1) > 0
    assert cost_1 > 0.0
    assert orders_2 == []
    assert cost_2 == 0.0
    assert state.cash == cash_after_1
    assert state.holdings == holdings_after_1


def test_execution_accounting_conservation_and_cash_floor() -> None:
    clients = generate_client_accounts(num_clients=1, seed=11)
    client = clients[0]
    executor = ExecutionAgent(ASSET_UNIVERSE)
    prices = np.linspace(80.0, 140.0, len(ASSET_UNIVERSE))

    state = PortfolioState(
        client_id=client.client_id,
        cash=client.initial_capital,
        holdings={a.ticker: 0.0 for a in ASSET_UNIVERSE},
        nav=client.initial_capital,
        peak_nav=client.initial_capital,
        current_drawdown=0.0,
    )
    target = np.zeros(len(ASSET_UNIVERSE))
    target[0] = 0.25
    target[1] = 0.25
    target[3] = 0.25

    executor.execute_rebalance(1, client, state, target, prices)
    recomputed_nav = state.cash + sum(
        state.holdings[a.ticker] * prices[i] for i, a in enumerate(ASSET_UNIVERSE)
    )
    assert abs(state.nav - recomputed_nav) < 1e-6
    assert state.cash >= client.mandate.min_cash_weight * state.nav - 1e-2


def test_no_lookahead_bias_in_market_signal() -> None:
    sim = MarketSimulator(ASSET_UNIVERSE, seed=99)
    mkt = sim.simulate(eval_days=100, warmup_days=60, scenario="normal")
    agent = MarketSignalAgent(ASSET_UNIVERSE)

    t_check = 90
    sig_clean = agent.observe(t_check, mkt.returns[: t_check + 1])

    corrupted_future = mkt.returns.copy()
    corrupted_future[t_check + 1 :] = -0.50
    sig_after = agent.observe(t_check, corrupted_future[: t_check + 1])

    assert sig_clean.regime == sig_after.regime
    assert np.allclose(sig_clean.expected_annual_returns, sig_after.expected_annual_returns)
    assert np.allclose(sig_clean.annual_cov, sig_after.annual_cov)


@pytest.mark.parametrize("scenario", ["normal", "crash", "stagflation", "credit_crisis"])
def test_50_clients_2_year_end_to_end_zero_breaches(scenario: str) -> None:
    clients = generate_client_accounts(num_clients=50, seed=42)
    orchestrator = PortfolioOrchestrator(ASSET_UNIVERSE)
    report = orchestrator.run_simulation(
        clients=clients,
        eval_days=504,
        warmup_days=60,
        scenario=scenario,  # type: ignore[arg-type]
        seed=42,
    )
    assert report.num_clients == 50
    assert report.num_days == 504
    assert report.total_compliance_breaches == 0
    assert report.total_unsuitable_trades == 0
    assert report.total_accounting_errors == 0
    assert report.total_runtime_sec < 45.0
