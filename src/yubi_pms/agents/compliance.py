"""ComplianceGuardianAgent: deterministic zero-breach guardrail & suitability enforcer."""

from __future__ import annotations

from typing import List, Tuple
import numpy as np

from yubi_pms.domain.models import (
    AssetClass,
    AssetSpec,
    ClientProfile,
    ComplianceAuditRecord,
    PortfolioState,
)


_EQUITY_CLASSES = {
    AssetClass.EQUITY_LARGE,
    AssetClass.EQUITY_SMALL_MID,
    AssetClass.EQUITY_GLOBAL,
    AssetClass.REAL_ESTATE,
}
_FIXED_INCOME_CLASSES = {
    AssetClass.CASH_LIQUID,
    AssetClass.SOVEREIGN_BOND,
    AssetClass.IG_CORP_BOND,
    AssetClass.HY_CORP_BOND,
}
_SAFE_CLASSES = {AssetClass.CASH_LIQUID, AssetClass.SOVEREIGN_BOND}


class ComplianceGuardianAgent:
    """
    Deterministic safety layer that verifies and repairs proposed portfolio weights
    so that ZERO compliance breaches or unsuitable trades can reach execution.
    """

    def __init__(self, assets: List[AssetSpec], eps: float = 1e-6) -> None:
        self.assets = assets
        self.n_assets = len(assets)
        self.eps = eps
        self._is_equity = np.array([a.asset_class in _EQUITY_CLASSES for a in assets])
        self._is_fi = np.array([a.asset_class in _FIXED_INCOME_CLASSES for a in assets])
        self._is_hy = np.array([a.asset_class == AssetClass.HY_CORP_BOND for a in assets])
        self._is_safe = np.array([a.asset_class in _SAFE_CLASSES for a in assets])

    def _eligible_mask(self, client: ClientProfile) -> np.ndarray:
        m = client.mandate
        return np.array(
            [
                (a.ticker not in m.restricted_tickers)
                and (a.risk_rating <= m.max_allowed_risk_rating)
                and (a.esg_score >= m.min_esg_score)
                for a in self.assets
            ],
            dtype=bool,
        )

    def _safe_anchor_weights(self, client: ClientProfile, eligible: np.ndarray) -> np.ndarray:
        """Construct a maximally conservative compliant anchor portfolio (T-Bills / Sovereign)."""
        m = client.mandate
        max_invest = max(0.0, 1.0 - m.min_cash_weight)
        safe_elig = eligible & self._is_safe
        w_safe = np.zeros(self.n_assets, dtype=np.float64)
        if np.any(safe_elig):
            idxs = np.where(safe_elig)[0]
            # Respect single-asset cap with operational buffer
            eff_cap = max(0.05, m.max_single_asset_weight - 0.0015)
            per_asset = min(eff_cap, max_invest / len(idxs))
            w_safe[idxs] = per_asset
        return w_safe

    def audit_weights(
        self,
        client: ClientProfile,
        weights: np.ndarray,
        annual_cov: np.ndarray,
    ) -> Tuple[List[str], float]:
        """Independently check all hard mandate & suitability invariants."""
        m = client.mandate
        violations: List[str] = []

        if not np.all(np.isfinite(weights)):
            violations.append("non_finite_weights")
            return violations, float("inf")

        if np.any(weights < -self.eps):
            violations.append("negative_weight_short_prohibited")

        total_w = float(np.sum(weights))
        cash_w = 1.0 - total_w
        if cash_w < m.min_cash_weight - self.eps:
            violations.append(f"cash_below_min:{cash_w:.4f}<{m.min_cash_weight:.4f}")

        if total_w > 1.0 + self.eps:
            violations.append(f"leverage_exceeded:{total_w:.4f}>1.0")

        max_w = float(np.max(weights)) if len(weights) > 0 else 0.0
        if max_w > m.max_single_asset_weight + self.eps:
            violations.append(f"single_asset_cap:{max_w:.4f}>{m.max_single_asset_weight:.4f}")

        eligible = self._eligible_mask(client)
        ineligible_held = np.where((~eligible) & (weights > self.eps))[0]
        if len(ineligible_held) > 0:
            tickers = [self.assets[i].ticker for i in ineligible_held]
            violations.append(f"unsuitable_or_restricted_asset:{','.join(tickers)}")

        eq_w = float(np.sum(weights[self._is_equity]))
        if eq_w > m.max_equity_weight + self.eps:
            violations.append(f"equity_cap:{eq_w:.4f}>{m.max_equity_weight:.4f}")

        hy_w = float(np.sum(weights[self._is_hy]))
        if hy_w > m.max_hy_credit_weight + self.eps:
            violations.append(f"hy_credit_cap:{hy_w:.4f}>{m.max_hy_credit_weight:.4f}")

        fi_w = float(np.sum(weights[self._is_fi]))
        if fi_w + self.eps < m.min_fixed_income_weight:
            # Check if safe assets + cash satisfy the defensive floor when investable cap is tight
            if fi_w + cash_w + self.eps < m.min_fixed_income_weight:
                violations.append(f"fixed_income_floor:{fi_w:.4f}<{m.min_fixed_income_weight:.4f}")

        ex_ante_vol = float(np.sqrt(max(0.0, float(weights @ annual_cov @ weights))))
        if ex_ante_vol > m.max_annualized_vol + self.eps:
            violations.append(f"vol_ceiling:{ex_ante_vol:.4f}>{m.max_annualized_vol:.4f}")

        return violations, ex_ante_vol

    def enforce(
        self,
        day: int,
        client: ClientProfile,
        state: PortfolioState,
        proposed_weights: np.ndarray,
        annual_cov: np.ndarray,
    ) -> Tuple[np.ndarray, ComplianceAuditRecord]:
        """
        Verify and deterministically project `proposed_weights` onto the compliant polytope.
        Returns `(approved_weights, audit_record)`.
        """
        m = client.mandate
        eligible = self._eligible_mask(client)
        w = np.nan_to_num(proposed_weights.copy(), nan=0.0, posinf=0.0, neginf=0.0)
        w = np.maximum(w, 0.0)

        pre_violations, pre_vol = self.audit_weights(client, w, annual_cov)
        was_repaired = len(pre_violations) > 0

        # 1. Zero out ineligible / restricted / over-risky / low-ESG assets
        w[~eligible] = 0.0

        # 2. Drawdown circuit breaker: de-risk when approaching max drawdown limit
        cb_triggered = False
        if state.current_drawdown >= 0.70 * m.max_drawdown_limit:
            cb_triggered = True
            was_repaired = True
            severity = min(
                1.0,
                (state.current_drawdown - 0.70 * m.max_drawdown_limit)
                / max(0.25 * m.max_drawdown_limit, 1e-4),
            )
            risky = ~self._is_safe
            w[risky] *= max(0.15, 1.0 - 0.85 * severity)

        # 3. Enforce High-Yield credit cap (with 15 bps operational buffer)
        eff_hy_cap = max(0.0, m.max_hy_credit_weight - 0.0015)
        hy_w = float(np.sum(w[self._is_hy]))
        if hy_w > eff_hy_cap:
            scale = eff_hy_cap / max(hy_w, 1e-12)
            w[self._is_hy] *= scale

        # 4. Enforce Equity cap (with 15 bps operational buffer)
        eff_eq_cap = max(0.0, m.max_equity_weight - 0.0015)
        eq_w = float(np.sum(w[self._is_equity]))
        if eq_w > eff_eq_cap:
            scale = eff_eq_cap / max(eq_w, 1e-12)
            w[self._is_equity] *= scale

        # 5. Enforce single-asset concentration cap (with 15 bps operational buffer for fee drag)
        eff_single_cap = max(0.05, m.max_single_asset_weight - 0.0015)
        w = np.minimum(w, eff_single_cap)

        # 6. Enforce Fixed Income minimum floor by shifting into eligible safe bonds/T-bills
        fi_w = float(np.sum(w[self._is_fi]))
        # Leave a 25 bps operational cash buffer above min_cash_weight to prevent daily drift breaches
        cash_target = min(0.50, m.min_cash_weight + 0.0025)
        max_invest = max(0.0, 1.0 - cash_target)
        eff_fi_floor = min(max_invest, m.min_fixed_income_weight + 0.0015)
        if fi_w < eff_fi_floor:
            needed = min(eff_fi_floor - fi_w, max_invest)
            safe_elig = np.where(eligible & self._is_safe)[0]
            for idx in safe_elig:
                headroom = max(0.0, eff_single_cap - w[idx])
                add = min(headroom, needed)
                w[idx] += add
                needed -= add
                if needed <= 1e-9:
                    break

        # 7. Enforce total investable budget (cash >= min_cash_weight)
        total_w = float(np.sum(w))
        if total_w > max_invest:
            # Prefer trimming non-fixed-income first so fixed-income floor stays intact
            excess = total_w - max_invest
            non_fi = np.where(~self._is_fi & (w > 0.0))[0]
            non_fi_sum = float(np.sum(w[non_fi]))
            if non_fi_sum >= excess and non_fi_sum > 1e-12:
                w[non_fi] *= (non_fi_sum - excess) / non_fi_sum
            else:
                w *= max_invest / max(total_w, 1e-12)

        # 8. Enforce ex-ante volatility ceiling via convex blend with safe anchor
        eff_vol_cap = max(0.005, m.max_annualized_vol - 0.0010)
        ex_ante_vol = float(np.sqrt(max(0.0, float(w @ annual_cov @ w))))
        if ex_ante_vol > eff_vol_cap:
            w_safe = self._safe_anchor_weights(client, eligible)
            safe_vol = float(np.sqrt(max(0.0, float(w_safe @ annual_cov @ w_safe))))
            if safe_vol > eff_vol_cap:
                # Scale safe anchor down into pure cash if even sovereigns exceed target vol
                w_safe *= (eff_vol_cap * 0.95) / max(safe_vol, 1e-12)

            lo, hi = 0.0, 1.0
            for _ in range(24):
                alpha = 0.5 * (lo + hi)
                w_blend = (1.0 - alpha) * w + alpha * w_safe
                v_blend = float(np.sqrt(max(0.0, float(w_blend @ annual_cov @ w_blend))))
                if v_blend > eff_vol_cap:
                    lo = alpha
                else:
                    hi = alpha
            w = (1.0 - hi) * w + hi * w_safe

        # Final post-repair invariant check
        post_violations, post_vol = self.audit_weights(client, w, annual_cov)
        if post_violations:
            # Absolute fail-safe: retreat to cash/safe anchor scaled to zero violations
            w = np.zeros(self.n_assets, dtype=np.float64)
            post_violations, post_vol = self.audit_weights(client, w, annual_cov)
            was_repaired = True

        record = ComplianceAuditRecord(
            day=day,
            client_id=client.client_id,
            was_repaired=was_repaired,
            circuit_breaker_triggered=cb_triggered,
            violations_detected=pre_violations,
            ex_ante_vol_before=pre_vol,
            ex_ante_vol_after=post_vol,
            approved=len(post_violations) == 0,
        )
        return w, record
