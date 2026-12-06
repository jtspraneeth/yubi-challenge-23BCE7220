"""CLI entry point for Yubi Autonomous Portfolio Management System."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from typing import List

from yubi_pms.domain.models import RiskTier, SimulationReport
from yubi_pms.domain.universe import ASSET_UNIVERSE, generate_client_accounts
from yubi_pms.engine.orchestrator import PortfolioOrchestrator
from yubi_pms.market.simulator import ScenarioType


def _print_report(report: SimulationReport) -> None:
    print("=" * 78)
    print(
        f"YUBI PMS SIMULATION | Scenario: {report.scenario.upper()} | "
        f"Clients: {report.num_clients} | Horizon: {report.num_days} days (2Y) | Seed: {report.seed}"
    )
    print("=" * 78)
    print(
        f"AUM Initial: ${report.total_aum_initial:,.2f}  ->  "
        f"AUM Final: ${report.total_aum_final:,.2f} "
        f"({((report.total_aum_final / report.total_aum_initial) - 1.0) * 100.0:+.2f}%)"
    )
    print(
        f"Invariants : Compliance Breaches={report.total_compliance_breaches} | "
        f"Unsuitable Trades={report.total_unsuitable_trades} | "
        f"Accounting Errors={report.total_accounting_errors}"
    )
    print(
        f"Guardrails : Repairs Applied={report.total_repairs_applied} | "
        f"Circuit-Breaker Activations={report.total_circuit_breaker_events}"
    )
    print(
        f"Quant Perf : Mean Sharpe={report.mean_sharpe:.3f} | "
        f"Median Sharpe={report.median_sharpe:.3f} | "
        f"Worst MaxDD={report.worst_max_drawdown_pct:.2f}%"
    )
    print(
        f"Latency/Day: p50={report.step_latency_p50_ms:.2f} ms | "
        f"p95={report.step_latency_p95_ms:.2f} ms | "
        f"p99={report.step_latency_p99_ms:.2f} ms | "
        f"Total Runtime={report.total_runtime_sec:.2f} s"
    )

    by_tier = defaultdict(list)
    for s in report.client_summaries:
        by_tier[s.risk_tier].append(s)

    print("-" * 78)
    print(
        f"{'Risk Tier':<14} {'Accts':>5} {'AvgRet%':>8} {'AvgVol%':>8} "
        f"{'Sharpe':>7} {'MaxDD%':>8} {'Breaches':>9}"
    )
    for tier in [
        RiskTier.CONSERVATIVE,
        RiskTier.MODERATE,
        RiskTier.BALANCED,
        RiskTier.GROWTH,
        RiskTier.AGGRESSIVE,
    ]:
        items = by_tier[tier]
        if not items:
            continue
        avg_ret = sum(x.annualized_return_pct for x in items) / len(items)
        avg_vol = sum(x.annualized_vol_pct for x in items) / len(items)
        avg_sh = sum(x.sharpe_ratio for x in items) / len(items)
        max_dd = max(x.max_drawdown_pct for x in items)
        br = sum(x.compliance_breaches + x.unsuitable_trades for x in items)
        print(
            f"{tier.value:<14} {len(items):>5d} {avg_ret:>8.2f} {avg_vol:>8.2f} "
            f"{avg_sh:>7.2f} {max_dd:>8.2f} {br:>9d}"
        )
    print("=" * 78)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Yubi Autonomous Multi-Agent Portfolio Management System"
    )
    parser.add_argument("--clients", type=int, default=50, help="Number of client accounts")
    parser.add_argument("--days", type=int, default=504, help="Simulation horizon in trading days")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=["normal", "crash", "stagflation", "credit_crisis"],
        choices=["normal", "crash", "stagflation", "credit_crisis"],
        help="Scenarios to run",
    )
    parser.add_argument("--json-out", type=str, default="", help="Optional path for JSON summary")
    args = parser.parse_args(argv)

    clients = generate_client_accounts(num_clients=args.clients, seed=args.seed)
    orchestrator = PortfolioOrchestrator(ASSET_UNIVERSE)

    reports = []
    for idx, sc in enumerate(args.scenarios):
        sc_typed: ScenarioType = sc  # type: ignore[assignment]
        report = orchestrator.run_simulation(
            clients=clients,
            eval_days=args.days,
            warmup_days=60,
            scenario=sc_typed,
            seed=args.seed + idx,
        )
        _print_report(report)
        reports.append(report)

    if args.json_out:
        payload = [
            {
                "scenario": r.scenario,
                "num_clients": r.num_clients,
                "num_days": r.num_days,
                "total_aum_initial": r.total_aum_initial,
                "total_aum_final": r.total_aum_final,
                "total_compliance_breaches": r.total_compliance_breaches,
                "total_unsuitable_trades": r.total_unsuitable_trades,
                "total_accounting_errors": r.total_accounting_errors,
                "mean_sharpe": r.mean_sharpe,
                "worst_max_drawdown_pct": r.worst_max_drawdown_pct,
                "step_latency_p50_ms": r.step_latency_p50_ms,
                "step_latency_p99_ms": r.step_latency_p99_ms,
                "total_runtime_sec": r.total_runtime_sec,
            }
            for r in reports
        ]
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    total_violations = sum(
        r.total_compliance_breaches + r.total_unsuitable_trades + r.total_accounting_errors
        for r in reports
    )
    return 0 if total_violations == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
