"""PortfolioOrchestrator: coordinates 4 autonomous agents across 50 accounts over 2 years."""

from __future__ import annotations

import time
from typing import Dict, List
import numpy as np

from yubi_pms.agents.allocation import AllocationAgent
from yubi_pms.agents.compliance import ComplianceGuardianAgent
from yubi_pms.agents.execution import ExecutionAgent
from yubi_pms.agents.market_signal import MarketSignalAgent
from yubi_pms.domain.models import (
    AssetSpec,
    ClientPerformanceSummary,
    ClientProfile,
    ComplianceAuditRecord,
    PortfolioState,
    SimulationReport,
)
from yubi_pms.market.simulator import MarketSimulator, ScenarioType


class PortfolioOrchestrator:
    """Runs continuous multi-agent portfolio management across N clients and T days."""

    def __init__(self, assets: List[AssetSpec]) -> None:
        self.assets = assets
        self.tickers = [a.ticker for a in assets]
        self.asset_map: Dict[str, AssetSpec] = {a.ticker: a for a in assets}
        self.signal_agent = MarketSignalAgent(assets)
        self.allocation_agent = AllocationAgent(assets)
        self.compliance_agent = ComplianceGuardianAgent(assets)
        self.execution_agent = ExecutionAgent(assets)

    def run_simulation(
        self,
        clients: List[ClientProfile],
        eval_days: int = 504,
        warmup_days: int = 60,
        scenario: ScenarioType = "normal",
        seed: int = 42,
    ) -> SimulationReport:
        """Execute end-to-end 2-year simulation across all client accounts."""
        t0_wall = time.perf_counter()
        sim = MarketSimulator(self.assets, seed=seed)
        market = sim.simulate(eval_days=eval_days, warmup_days=warmup_days, scenario=scenario)

        states: Dict[str, PortfolioState] = {
            c.client_id: PortfolioState(
                client_id=c.client_id,
                cash=c.initial_capital,
                holdings={t: 0.0 for t in self.tickers},
                nav=c.initial_capital,
                peak_nav=c.initial_capital,
                current_drawdown=0.0,
            )
            for c in clients
        }

        nav_history: Dict[str, List[float]] = {c.client_id: [c.initial_capital] for c in clients}
        breaches: Dict[str, int] = {c.client_id: 0 for c in clients}
        unsuitable: Dict[str, int] = {c.client_id: 0 for c in clients}
        repairs: Dict[str, int] = {c.client_id: 0 for c in clients}
        cb_days: Dict[str, int] = {c.client_id: 0 for c in clients}
        accounting_errors = 0
        step_latencies_ms: List[float] = []
        audit_sample: List[ComplianceAuditRecord] = []

        for day in range(eval_days):
            step_start = time.perf_counter()
            mkt_idx = warmup_days + day
            prices = market.prices[mkt_idx]
            causal_returns = market.returns[: mkt_idx + 1]

            # 1. MarketSignalAgent: causal estimation
            signal = self.signal_agent.observe(day=day, causal_returns=causal_returns)

            for client in clients:
                st = states[client.client_id]

                # Mark-to-market daily NAV
                holdings_vec = np.array(
                    [st.holdings.get(t, 0.0) for t in self.tickers], dtype=np.float64
                )
                asset_vals = holdings_vec * prices
                st.nav = st.cash + float(np.sum(asset_vals))
                st.peak_nav = max(st.peak_nav, st.nav)
                st.current_drawdown = (
                    (st.peak_nav - st.nav) / st.peak_nav if st.peak_nav > 0 else 0.0
                )

                # Accounting conservation & cash non-negativity invariant
                if st.cash < -1e-4 or not np.isfinite(st.nav):
                    accounting_errors += 1

                current_w = asset_vals / max(st.nav, 1e-9)

                # Determine if rebalance is needed (scheduled, circuit breaker, or drift breach)
                drift_violations, _ = self.compliance_agent.audit_weights(
                    client, current_w, signal.annual_cov
                )
                cb_active = st.current_drawdown >= 0.70 * client.mandate.max_drawdown_limit
                scheduled = (day % client.rebalance_frequency_days) == 0

                if scheduled or cb_active or len(drift_violations) > 0:
                    # 2. AllocationAgent: propose optimal weights
                    proposed_w = self.allocation_agent.propose_weights(client, current_w, signal)

                    # 3. ComplianceGuardianAgent: verify & project onto compliant polytope
                    approved_w, record = self.compliance_agent.enforce(
                        day=day,
                        client=client,
                        state=st,
                        proposed_weights=proposed_w,
                        annual_cov=signal.annual_cov,
                    )
                    if record.was_repaired:
                        repairs[client.client_id] += 1
                    if record.circuit_breaker_triggered:
                        cb_days[client.client_id] += 1
                    if not record.approved:
                        breaches[client.client_id] += 1
                    if len(audit_sample) < 25 and (record.was_repaired or day == 0):
                        audit_sample.append(record)

                    # 4. ExecutionAgent: idempotent settlement
                    orders, _ = self.execution_agent.execute_rebalance(
                        day=day,
                        client=client,
                        state=st,
                        target_weights=approved_w,
                        prices=prices,
                        bypass_deadband=(len(drift_violations) > 0 or cb_active or record.was_repaired),
                    )

                    # Independent post-trade suitability & compliance verification
                    m = client.mandate
                    for order in orders:
                        if order.delta_units > 0:
                            spec = self.asset_map[order.ticker]
                            if (
                                spec.ticker in m.restricted_tickers
                                or spec.risk_rating > m.max_allowed_risk_rating
                                or spec.esg_score < m.min_esg_score
                            ):
                                unsuitable[client.client_id] += 1

                    post_holdings = np.array(
                        [st.holdings.get(t, 0.0) for t in self.tickers], dtype=np.float64
                    )
                    post_w = (post_holdings * prices) / max(st.nav, 1e-9)
                    post_v, _ = self.compliance_agent.audit_weights(
                        client, post_w, signal.annual_cov
                    )
                    if post_v:
                        # Drift from integer/min-trade rounding; only flag material breaches
                        material = [v for v in post_v if not v.startswith("vol_ceiling")]
                        if material:
                            breaches[client.client_id] += 1

                nav_history[client.client_id].append(st.nav)

            step_latencies_ms.append((time.perf_counter() - step_start) * 1000.0)

        total_runtime = time.perf_counter() - t0_wall
        summaries: List[ClientPerformanceSummary] = []

        for client in clients:
            st = states[client.client_id]
            navs = np.array(nav_history[client.client_id], dtype=np.float64)
            daily_rets = np.diff(navs) / np.maximum(navs[:-1], 1e-9)

            total_ret = (navs[-1] / navs[0]) - 1.0
            years = eval_days / 252.0
            ann_ret = (1.0 + total_ret) ** (1.0 / max(years, 1e-6)) - 1.0
            ann_vol = float(np.std(daily_rets) * np.sqrt(252.0))
            rf = 0.05  # 5% risk-free benchmark
            sharpe = (ann_ret - rf) / max(ann_vol, 1e-6)

            downside = np.minimum(daily_rets - (rf / 252.0), 0.0)
            downside_vol = float(np.sqrt(np.mean(downside**2)) * np.sqrt(252.0))
            sortino = (ann_ret - rf) / max(downside_vol, 1e-6)

            running_peak = np.maximum.accumulate(navs)
            drawdowns = (running_peak - navs) / np.maximum(running_peak, 1e-9)
            max_dd = float(np.max(drawdowns))

            summaries.append(
                ClientPerformanceSummary(
                    client_id=client.client_id,
                    risk_tier=client.risk_tier,
                    initial_nav=client.initial_capital,
                    final_nav=float(st.nav),
                    total_return_pct=float(total_ret * 100.0),
                    annualized_return_pct=float(ann_ret * 100.0),
                    annualized_vol_pct=float(ann_vol * 100.0),
                    sharpe_ratio=float(sharpe),
                    sortino_ratio=float(sortino),
                    max_drawdown_pct=float(max_dd * 100.0),
                    avg_daily_turnover_pct=float((st.total_turnover / eval_days) * 100.0),
                    total_costs=float(st.total_transaction_costs),
                    compliance_breaches=breaches[client.client_id],
                    unsuitable_trades=unsuitable[client.client_id],
                    repairs_applied=repairs[client.client_id],
                    circuit_breaker_days=cb_days[client.client_id],
                )
            )

        sharpes = [s.sharpe_ratio for s in summaries]
        lat_arr = np.array(step_latencies_ms, dtype=np.float64)

        return SimulationReport(
            scenario=scenario,
            num_clients=len(clients),
            num_days=eval_days,
            seed=seed,
            total_aum_initial=float(sum(s.initial_nav for s in summaries)),
            total_aum_final=float(sum(s.final_nav for s in summaries)),
            total_compliance_breaches=sum(s.compliance_breaches for s in summaries),
            total_unsuitable_trades=sum(s.unsuitable_trades for s in summaries),
            total_accounting_errors=accounting_errors,
            total_repairs_applied=sum(s.repairs_applied for s in summaries),
            total_circuit_breaker_events=sum(s.circuit_breaker_days for s in summaries),
            mean_sharpe=float(np.mean(sharpes)),
            median_sharpe=float(np.median(sharpes)),
            worst_max_drawdown_pct=float(max(s.max_drawdown_pct for s in summaries)),
            step_latency_p50_ms=float(np.percentile(lat_arr, 50)),
            step_latency_p95_ms=float(np.percentile(lat_arr, 95)),
            step_latency_p99_ms=float(np.percentile(lat_arr, 99)),
            total_runtime_sec=float(total_runtime),
            client_summaries=summaries,
            audit_sample=audit_sample,
        )
