# Yubi Autonomous Portfolio Management System (`yubi-pms`)

**Problem Statement 5 — Autonomous Portfolio Management System**

An enterprise-grade, deterministic multi-agent portfolio management engine managing **50 heterogeneous client accounts** across **5 risk tiers** (`CONSERVATIVE`, `MODERATE`, `BALANCED`, `GROWTH`, `AGGRESSIVE`) over a simulated **2-year (504 trading days)** horizon with **zero compliance breaches, zero unsuitable trades, and exact accounting conservation**.

---

## Repository Structure

```text
.
├── README.md               # Architecture, execution flow, and one-command run instructions
├── SUBMISSION.md           # Technical engineering write-up (<= 800 words)
├── Dockerfile              # Reproducible production container
├── Makefile                # Convenience targets (`make run`, `make test`, `make docker-run`)
├── pyproject.toml          # Pinned project metadata & dependencies
├── uv.lock                 # Exact cryptographic dependency lockfile
├── src/yubi_pms/
│   ├── domain/             # Client mandates, 12-asset universe, immutable audit records
│   ├── market/             # Markov regime-switching correlated multi-asset simulator
│   ├── agents/             # MarketSignal, Allocation, ComplianceGuardian, Execution agents
│   ├── engine/             # PortfolioOrchestrator (50-client, 504-day coordinator)
│   └── cli.py              # CLI runner & quantitative benchmark reporter
└── tests/
    └── test_invariants.py  # Unit, adversarial stress, and invariant verification suite
```

---

## Multi-Agent Execution Flow

1. **`MarketSignalAgent`** (`src/yubi_pms/agents/market_signal.py`): Strictly causal observer (`returns[:t+1]`). Computes EWMA expected returns, Ledoit-Wolf–style shrinkage covariance, and classifies the current market regime (`LOW_VOL_BULL`, `NORMAL`, `ELEVATED_VOL`, `CRISIS_STRESS`).
2. **`AllocationAgent`** (`src/yubi_pms/agents/allocation.py`): Solves a regime-adaptive, turnover-penalized mean-variance optimization problem via projected gradient onto the bounded probability simplex for each client's risk aversion $\lambda_c$.
3. **`ComplianceGuardianAgent`** (`src/yubi_pms/agents/compliance.py`): Deterministic, non-overridable safety layer. Enforces restricted lists, risk-rating ceilings, ESG floors, single-asset caps, equity/HY caps, fixed-income/cash floors, drawdown circuit-breakers, and ex-ante volatility ceilings via polytope projection. Logs an immutable `ComplianceAuditRecord`.
4. **`ExecutionAgent`** (`src/yubi_pms/agents/execution.py`): Enforces batch idempotency (`(day, client_id, weights_hash)`), executes sells before buys with bps transaction costs, preserves minimum cash reserves, and verifies exact NAV accounting conservation.

---

## One-Command Execution Routine

### Using `uv` (Local, < 5 seconds)
```bash
uv run --frozen pytest && uv run --frozen yubi-pms --clients 50 --days 504
```
Or with `make`:
```bash
make run
```

### Using Docker
```bash
docker build -t yubi-pms:latest . && docker run --rm yubi-pms:latest
```
