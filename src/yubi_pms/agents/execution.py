"""ExecutionAgent: idempotent order generation, slippage accounting, and cash-safe settlement."""

from __future__ import annotations

import hashlib
from typing import Dict, List, Tuple
import numpy as np

from yubi_pms.domain.models import AssetSpec, ClientProfile, PortfolioState, TradeOrder


class ExecutionAgent:
    """Executes approved target weights with idempotency and strict accounting conservation."""

    def __init__(self, assets: List[AssetSpec], min_trade_weight: float = 0.0005) -> None:
        self.assets = assets
        self.tickers = [a.ticker for a in assets]
        self.bps = np.array([a.transaction_cost_bps for a in assets], dtype=np.float64)
        self.min_trade_weight = min_trade_weight

    @staticmethod
    def _batch_key(day: int, client_id: str, target_weights: np.ndarray) -> str:
        digest = hashlib.sha256(np.round(target_weights, 8).tobytes()).hexdigest()[:16]
        return f"{day}:{client_id}:{digest}"

    def execute_rebalance(
        self,
        day: int,
        client: ClientProfile,
        state: PortfolioState,
        target_weights: np.ndarray,
        prices: np.ndarray,
        bypass_deadband: bool = False,
    ) -> Tuple[List[TradeOrder], float]:
        """
        Rebalance `state` toward `target_weights` at `prices`.
        Returns `(executed_orders, total_cost_paid)`.
        """
        batch_key = self._batch_key(day, client.client_id, target_weights)
        if batch_key in state.executed_batch_keys:
            return [], 0.0  # Idempotent guard: zero double-allocation

        price_map: Dict[str, float] = {t: float(p) for t, p in zip(self.tickers, prices)}
        current_nav = state.cash + sum(
            state.holdings.get(t, 0.0) * price_map[t] for t in self.tickers
        )
        if current_nav <= 0.0:
            state.executed_batch_keys.add(batch_key)
            return [], 0.0

        current_units = np.array(
            [state.holdings.get(t, 0.0) for t in self.tickers], dtype=np.float64
        )
        current_values = current_units * prices
        current_weights = current_values / current_nav

        # Deadband filter to avoid micro-churn, but NEVER skip trades when cash is below floor or fixing drift
        delta_w = target_weights - current_weights
        cash_shortfall = state.cash < client.mandate.min_cash_weight * current_nav
        if not cash_shortfall and not bypass_deadband:
            delta_w[np.abs(delta_w) < self.min_trade_weight] = 0.0
        # Always allow full exit of restricted/zero-target positions
        zero_exit = (target_weights <= 1e-9) & (current_weights > 1e-9)
        delta_w[zero_exit] = -current_weights[zero_exit]

        desired_delta_dollars = delta_w * current_nav
        orders: List[TradeOrder] = []
        total_cost = 0.0
        turnover_dollars = 0.0

        # 1. Execute SELLS first to free cash
        for idx, ticker in enumerate(self.tickers):
            d_val = float(desired_delta_dollars[idx])
            if d_val >= -1e-6:
                continue
            p = float(prices[idx])
            sell_units = min(current_units[idx], abs(d_val) / p)
            if sell_units <= 1e-9:
                continue
            notional = sell_units * p
            cost = notional * (float(self.bps[idx]) / 10_000.0)
            state.holdings[ticker] = max(0.0, current_units[idx] - sell_units)
            state.cash += notional - cost
            total_cost += cost
            turnover_dollars += notional
            orders.append(
                TradeOrder(
                    client_id=client.client_id,
                    day=day,
                    ticker=ticker,
                    delta_units=-sell_units,
                    price=p,
                    notional=notional,
                    estimated_cost=cost,
                )
            )

        # 2. Execute BUYS while strictly preserving minimum cash reserve
        min_cash_dollars = client.mandate.min_cash_weight * current_nav
        available_cash = max(0.0, state.cash - min_cash_dollars)

        buy_indices = [i for i, v in enumerate(desired_delta_dollars) if v > 1e-6]
        total_buy_needed = sum(
            float(desired_delta_dollars[i]) * (1.0 + float(self.bps[i]) / 10_000.0)
            for i in buy_indices
        )
        buy_scale = 1.0
        if total_buy_needed > available_cash and total_buy_needed > 1e-9:
            buy_scale = available_cash / total_buy_needed

        for idx in buy_indices:
            ticker = self.tickers[idx]
            p = float(prices[idx])
            fee_rate = float(self.bps[idx]) / 10_000.0
            notional = float(desired_delta_dollars[idx]) * buy_scale
            cost = notional * fee_rate
            if notional + cost > state.cash - min_cash_dollars + 1e-6:
                continue
            buy_units = notional / p
            if buy_units <= 1e-9:
                continue
            state.holdings[ticker] = state.holdings.get(ticker, 0.0) + buy_units
            state.cash -= notional + cost
            total_cost += cost
            turnover_dollars += notional
            orders.append(
                TradeOrder(
                    client_id=client.client_id,
                    day=day,
                    ticker=ticker,
                    delta_units=buy_units,
                    price=p,
                    notional=notional,
                    estimated_cost=cost,
                )
            )

        # Update accounting & tracking metrics
        state.total_transaction_costs += total_cost
        state.total_turnover += 0.5 * (turnover_dollars / max(current_nav, 1e-9))
        state.nav = state.cash + sum(
            state.holdings.get(t, 0.0) * float(prices[i]) for i, t in enumerate(self.tickers)
        )
        state.peak_nav = max(state.peak_nav, state.nav)
        state.current_drawdown = (
            (state.peak_nav - state.nav) / state.peak_nav if state.peak_nav > 0 else 0.0
        )
        state.executed_batch_keys.add(batch_key)
        return orders, total_cost
