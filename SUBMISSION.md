**Submission Header:** Problem 5 – Autonomous Portfolio Management System  
**Candidate Name:** Teja Sri Praneeth  
**Institution & Roll Identifier:** [College Name] | 23BCE7220  
**GitHub Repository Link:** https://github.com/jtspraneeth/yubi-challenge-23BCE7220  
**Target Commit Hash:** [Exact 7-to-40 character SHA]  

---

### 1. Problem Definition
Manage 50 heterogeneous client accounts across a simulated two-year horizon (504 trading days) using an autonomous multi-agent system with **zero compliance breaches**, **zero unsuitable trades**, and **exact accounting conservation** under both normal and adversarial market regimes.

### 2. Solution Approach with Use Case
From a wealth-advisor perspective, the system operates in four deterministic stages per trading day:
1. **Market Sensing:** `MarketSignalAgent` ingests causal returns (`<= t`) to classify the market regime and estimate covariance.
2. **Client Optimization:** For each account needing rebalancing (scheduled, drift-triggered, or drawdown-triggered), `AllocationAgent` proposes risk-adjusted target weights.
3. **Hard Compliance Gate:** `ComplianceGuardianAgent` audits and deterministically projects proposals onto each client's compliant mandate polytope, logging an immutable `ComplianceAuditRecord`.
4. **Idempotent Settlement:** `ExecutionAgent` generates cash-safe orders (sells before buys), deducts bps slippage, and enforces exact NAV conservation.

**Key Decision Trade-Off:** We chose a deterministic polytope-projection guardrail over soft penalty terms in the optimizer. Soft penalties can still leak violations during regime spikes; hard projection guarantees zero breaches by construction.

### 3. User Interface Design
The system exposes a structured CLI (`yubi-pms`) outputting per-scenario KPIs, invariant counters, latency percentiles, and tier-level risk/return tables, plus optional `--json-out` export for downstream wealth dashboards.

### 4. System Architecture & Technical Approach
- **Market Model (`MarketSimulator`):** Markov regime-switching correlated Geometric Brownian Motion with crisis jump-diffusion across 12 instruments (T-Bills, Sovereign/AAA/BBB/HY bonds, Large/Small/Global equities, REITs, Gold).
- **Signal Estimation (`MarketSignalAgent`):** Exponentially weighted covariance (20-day half-life) with 25% diagonal shrinkage (`AnnualCov = 252 * (0.75 * S + 0.25 * diag(S)) + 1e-7 * I`) for guaranteed positive-definiteness.
- **Optimization (`AllocationAgent`):** Solves $\max_w \hat{\mu}^\top w - \frac{\lambda_{\text{eff}}}{2} w^\top \hat{\Sigma} w - \gamma \|w - w_{\text{prev}}\|^2$ via projected gradient onto the bounded simplex (`0 <= w_i <= cap`, `sum(w) = 1 - cash_target`).

### 5. Invariants, Concurrency & Edge Conditions
Guaranteed non-negotiable invariants:
1. **Zero Unsuitable Trades:** Restricted tickers, `risk_rating > max_allowed_risk_rating`, and `esg_score < min_esg_score` are zeroed before optimization and execution.
2. **Zero Compliance Breaches:** Single-asset caps, equity/HY caps, fixed-income/cash floors, and ex-ante volatility ceilings (`sqrt(w^T Sigma w) <= max_vol`) are enforced via polytope projection and convex bisection toward a sovereign/T-Bill anchor.
3. **Drawdown Circuit Breaker:** At `drawdown >= 0.70 * max_drawdown_limit`, risky assets are scaled down proportionally.
4. **Idempotency & Conservation:** `(day, client_id, sha256(weights))` prevents double-allocation; `cash + sum(holdings * price) == NAV` and `cash >= min_cash_weight * NAV` hold at every step.

Targeted edge cases in `tests/test_invariants.py`: NaN/Inf/negative short weights, 200% concentration proposals, replay idempotency, look-ahead bias corruption, and 4 full 2-year stress scenarios (`normal`, `crash`, `stagflation`, `credit_crisis`).

### 6. Empirical Benchmarks & Performance Metrics
Environment: Python 3.12.14, NumPy 2.1.3, 50 clients ($138.06M initial AUM), 504 trading days + 60-day warmup, `uv run --frozen --offline`:

| Scenario | Final AUM | Mean Sharpe | Worst MaxDD | p50 / p99 Step Latency | Breaches / Unsuitable |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `normal` | $161.82M (+17.21%) | 0.495 | 11.84% | 31.70 ms / 271.40 ms | **0 / 0** |
| `crash` | $133.62M (-3.22%) | -0.891 | 22.68% | 77.30 ms / 291.56 ms | **0 / 0** |
| `stagflation` | $131.12M (-5.03%) | -1.055 | 23.17% | 127.12 ms / 298.00 ms | **0 / 0** |
| `credit_crisis` | $143.38M (+3.85%) | -0.388 | 16.54% | 43.45 ms / 277.83 ms | **0 / 0** |

All 10 `pytest` invariant & scenario tests pass in **122.20s**.

### 7. Trade-Off Analysis & Scalability Limits
- **Trade-Off:** Operational 15–25 bps buffers inside `ComplianceGuardianAgent` slightly reduce peak risk-on utilization in exchange for eliminating post-fee boundary drift.
- **10× Bottleneck:** At 500+ clients, the sequential Python per-client loop (`~30–127 ms/day` for 50 clients) becomes CPU-bound (~1.2s/day). **Remediation:** Batch per-tier matrix operations in NumPy or distribute client optimization across worker processes via `ProcessPoolExecutor`/Ray, since client accounts are embarrassingly parallel within each trading day.

### 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Antigravity AI coding assistant (Gemini 4 Hydrogen).
- **Flawed Logic Diagnosed & Fixed:**
  1. *Enum Coercion Bug:* `self.rng.choice(regime_list)` coerced `MarketRegime(str, Enum)` elements into `np.str_`, causing `KeyError` during regime lookup. Fixed by sampling integer indices (`int(self.rng.choice(len(regime_list)))`).
  2. *Post-Fee Boundary Drift & Deadband Oscillation:* Initially, `AllocationAgent` targeted exact mandate boundaries (e.g., `single_asset_cap = 0.30`, `min_cash = 0.08`) while `ExecutionAgent` applied a 20 bps trade deadband and deducted bps fees from `NAV`. Fee drag pushed post-trade weights `0.0001` past the cap, triggering daily re-breaches. Fixed by introducing a 15–25 bps operational buffer in `ComplianceGuardianAgent` and bypassing the deadband on repaired/drift-triggered rebalances.
