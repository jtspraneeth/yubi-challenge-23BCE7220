"""Investable multi-asset universe and 50-client heterogeneous account generator."""

from __future__ import annotations

from typing import List
import numpy as np

from yubi_pms.domain.models import (
    AssetClass,
    AssetSpec,
    ClientProfile,
    MandateConstraints,
    RiskTier,
)

ASSET_UNIVERSE: List[AssetSpec] = [
    AssetSpec(
        ticker="TBILL_91D",
        name="91-Day Sovereign T-Bill ETF",
        asset_class=AssetClass.CASH_LIQUID,
        risk_rating=1,
        base_annual_return=0.055,
        base_annual_vol=0.008,
        esg_score=85.0,
        liquidity_tier=1,
        transaction_cost_bps=1.0,
    ),
    AssetSpec(
        ticker="GSEC_5Y",
        name="5Y Sovereign Government Bond",
        asset_class=AssetClass.SOVEREIGN_BOND,
        risk_rating=1,
        base_annual_return=0.064,
        base_annual_vol=0.042,
        esg_score=84.0,
        liquidity_tier=1,
        transaction_cost_bps=2.0,
    ),
    AssetSpec(
        ticker="GSEC_10Y",
        name="10Y Sovereign Government Bond",
        asset_class=AssetClass.SOVEREIGN_BOND,
        risk_rating=2,
        base_annual_return=0.068,
        base_annual_vol=0.068,
        esg_score=84.0,
        liquidity_tier=1,
        transaction_cost_bps=2.5,
    ),
    AssetSpec(
        ticker="CORP_AAA",
        name="AAA Corporate Bond Index",
        asset_class=AssetClass.IG_CORP_BOND,
        risk_rating=2,
        base_annual_return=0.074,
        base_annual_vol=0.052,
        esg_score=76.0,
        liquidity_tier=1,
        transaction_cost_bps=4.0,
    ),
    AssetSpec(
        ticker="CORP_BBB",
        name="Investment Grade A/BBB Bond",
        asset_class=AssetClass.IG_CORP_BOND,
        risk_rating=3,
        base_annual_return=0.083,
        base_annual_vol=0.074,
        esg_score=68.0,
        liquidity_tier=2,
        transaction_cost_bps=6.0,
    ),
    AssetSpec(
        ticker="HY_CREDIT",
        name="High-Yield Corporate Credit",
        asset_class=AssetClass.HY_CORP_BOND,
        risk_rating=4,
        base_annual_return=0.098,
        base_annual_vol=0.115,
        esg_score=52.0,
        liquidity_tier=3,
        transaction_cost_bps=12.0,
    ),
    AssetSpec(
        ticker="EQ_LARGE",
        name="Large-Cap Core Equity",
        asset_class=AssetClass.EQUITY_LARGE,
        risk_rating=3,
        base_annual_return=0.115,
        base_annual_vol=0.155,
        esg_score=74.0,
        liquidity_tier=1,
        transaction_cost_bps=3.5,
    ),
    AssetSpec(
        ticker="EQ_LOWVOL",
        name="Large-Cap Dividend & Low-Vol Equity",
        asset_class=AssetClass.EQUITY_LARGE,
        risk_rating=3,
        base_annual_return=0.098,
        base_annual_vol=0.120,
        esg_score=78.0,
        liquidity_tier=1,
        transaction_cost_bps=4.0,
    ),
    AssetSpec(
        ticker="EQ_MIDSMALL",
        name="Mid & Small-Cap Growth Equity",
        asset_class=AssetClass.EQUITY_SMALL_MID,
        risk_rating=5,
        base_annual_return=0.138,
        base_annual_vol=0.225,
        esg_score=62.0,
        liquidity_tier=2,
        transaction_cost_bps=8.0,
    ),
    AssetSpec(
        ticker="EQ_GLOBAL",
        name="Global Developed Market Equity",
        asset_class=AssetClass.EQUITY_GLOBAL,
        risk_rating=4,
        base_annual_return=0.118,
        base_annual_vol=0.170,
        esg_score=75.0,
        liquidity_tier=1,
        transaction_cost_bps=5.0,
    ),
    AssetSpec(
        ticker="REIT_COM",
        name="Commercial Real Estate Trust",
        asset_class=AssetClass.REAL_ESTATE,
        risk_rating=4,
        base_annual_return=0.095,
        base_annual_vol=0.150,
        esg_score=70.0,
        liquidity_tier=2,
        transaction_cost_bps=7.0,
    ),
    AssetSpec(
        ticker="GOLD_ETF",
        name="Sovereign Gold Hedge ETF",
        asset_class=AssetClass.COMMODITY_GOLD,
        risk_rating=3,
        base_annual_return=0.072,
        base_annual_vol=0.135,
        esg_score=65.0,
        liquidity_tier=1,
        transaction_cost_bps=3.0,
    ),
]


_TIER_TEMPLATES = {
    RiskTier.CONSERVATIVE: dict(
        risk_aversion=8.5,
        max_single_asset_weight=0.30,
        min_cash_weight=0.08,
        max_equity_weight=0.15,
        min_fixed_income_weight=0.65,
        max_hy_credit_weight=0.00,
        max_annualized_vol=0.055,
        max_drawdown_limit=0.06,
        max_allowed_risk_rating=3,
    ),
    RiskTier.MODERATE: dict(
        risk_aversion=5.5,
        max_single_asset_weight=0.28,
        min_cash_weight=0.06,
        max_equity_weight=0.35,
        min_fixed_income_weight=0.45,
        max_hy_credit_weight=0.05,
        max_annualized_vol=0.085,
        max_drawdown_limit=0.10,
        max_allowed_risk_rating=4,
    ),
    RiskTier.BALANCED: dict(
        risk_aversion=3.8,
        max_single_asset_weight=0.25,
        min_cash_weight=0.05,
        max_equity_weight=0.55,
        min_fixed_income_weight=0.25,
        max_hy_credit_weight=0.10,
        max_annualized_vol=0.115,
        max_drawdown_limit=0.15,
        max_allowed_risk_rating=4,
    ),
    RiskTier.GROWTH: dict(
        risk_aversion=2.4,
        max_single_asset_weight=0.25,
        min_cash_weight=0.03,
        max_equity_weight=0.75,
        min_fixed_income_weight=0.10,
        max_hy_credit_weight=0.15,
        max_annualized_vol=0.155,
        max_drawdown_limit=0.22,
        max_allowed_risk_rating=5,
    ),
    RiskTier.AGGRESSIVE: dict(
        risk_aversion=1.5,
        max_single_asset_weight=0.30,
        min_cash_weight=0.02,
        max_equity_weight=0.90,
        min_fixed_income_weight=0.00,
        max_hy_credit_weight=0.20,
        max_annualized_vol=0.195,
        max_drawdown_limit=0.28,
        max_allowed_risk_rating=5,
    ),
}


def generate_client_accounts(num_clients: int = 50, seed: int = 42) -> List[ClientProfile]:
    """Generate `num_clients` heterogeneous client accounts across all 5 risk tiers."""
    rng = np.random.default_rng(seed)
    tiers = [
        RiskTier.CONSERVATIVE,
        RiskTier.MODERATE,
        RiskTier.BALANCED,
        RiskTier.GROWTH,
        RiskTier.AGGRESSIVE,
    ]
    clients: List[ClientProfile] = []
    optional_restrictions = ["HY_CREDIT", "REIT_COM", "GOLD_ETF", "EQ_MIDSMALL"]

    for i in range(num_clients):
        tier = tiers[i % len(tiers)]
        tmpl = _TIER_TEMPLATES[tier]
        client_id = f"YUBI-CL-{i + 1:03d}"

        # Log-uniform AUM between $250k and $12M
        initial_capital = float(np.round(np.exp(rng.uniform(np.log(250_000), np.log(12_000_000))), -2))
        risk_aversion = float(np.round(tmpl["risk_aversion"] * rng.uniform(0.90, 1.12), 2))
        rebal_freq = int(rng.choice([5, 10, 21]))  # weekly, bi-weekly, monthly

        # ESG mandate for ~30% of clients
        min_esg = 68.0 if (i % 3 == 0) else 0.0

        # Client-specific restricted tickers for ~20% of clients
        restricted = frozenset(
            [optional_restrictions[i % len(optional_restrictions)]] if (i % 5 == 0) else []
        )

        mandate = MandateConstraints(
            max_single_asset_weight=float(tmpl["max_single_asset_weight"]),
            min_cash_weight=float(tmpl["min_cash_weight"]),
            max_equity_weight=float(tmpl["max_equity_weight"]),
            min_fixed_income_weight=float(tmpl["min_fixed_income_weight"]),
            max_hy_credit_weight=float(tmpl["max_hy_credit_weight"]),
            max_annualized_vol=float(tmpl["max_annualized_vol"]),
            max_drawdown_limit=float(tmpl["max_drawdown_limit"]),
            max_allowed_risk_rating=int(tmpl["max_allowed_risk_rating"]),
            min_esg_score=min_esg,
            restricted_tickers=restricted,
            max_daily_turnover=0.35,
        )

        clients.append(
            ClientProfile(
                client_id=client_id,
                name=f"Client Account {i + 1:03d} ({tier.value})",
                risk_tier=tier,
                initial_capital=initial_capital,
                risk_aversion=risk_aversion,
                rebalance_frequency_days=rebal_freq,
                mandate=mandate,
            )
        )
    return clients
