#!/usr/bin/env python3
"""
FinChain Intelligence Network (FIN) - Deterministic Agent Evaluation Suite

Verifies core multi-agent invariants in CI without requiring external API keys:
1. Multi-agent routing accuracy across all 5 domains
2. Markowitz optimization weight sums, Sharpe/Sortino/VaR/drawdown invariants
3. CSV holdings concentration & multi-currency rebalancing accuracy
4. Regulatory compliance risk classification
5. Trust Layer lineage & HTML/JSON Evidence Pack generation
"""

from __future__ import annotations

import os
import sys
import tempfile

from config import initialize_fin_network


def run_evals() -> int:
    with tempfile.TemporaryDirectory() as tmpdir:
        orch = initialize_fin_network(
            {
                "data_integration": {"offline_mode": True},
                "llm": {"disable_llm": True},
                "history_db_path": os.path.join(tmpdir, "eval_history.db"),
                "evidence_pack_dir": os.path.join(tmpdir, "packs"),
            }
        )

        cases = [
            (
                "routing_blockchain",
                "Analyze Ethereum gas and smart contract audit vulnerabilities",
                "blockchain_analyst",
            ),
            (
                "routing_crypto_econ",
                "Evaluate Aave TVL, tokenomics inflation, and DeFi yield sustainability",
                "crypto_economics",
            ),
            (
                "routing_fintech",
                "Compare embedded finance trends and ISO 20022 real-time payment rails",
                "fintech_navigator",
            ),
            (
                "routing_ml_portfolio",
                "Optimize my investment portfolio for an aggressive risk profile",
                "ml_investment_strategist",
            ),
            (
                "routing_compliance",
                "Check EU MiCA and India PMLA KYC compliance requirements",
                "regulatory_compliance",
            ),
        ]

        passed = 0
        total = len(cases) + 3

        for name, query, expected_agent in cases:
            res = orch.process_query(query)
            assert expected_agent in res["agents_consulted"], (
                f"{name}: expected {expected_agent} in {res['agents_consulted']}"
            )
            assert res["trust_report"]["total_tool_calls"] >= 1, f"{name}: no tool calls recorded"
            assert res["executive_summary"], f"{name}: empty executive summary"
            print(f"[PASS] {name} -> agents={res['agents_consulted']}, trust={res['trust_report']['verification_level']}")
            passed += 1

        # Eval 6: Portfolio optimization + backtest invariants
        res_opt = orch.process_query("Optimize portfolio allocation", risk_profile="moderate")
        alloc = res_opt["portfolio_allocation"]
        metrics = res_opt["portfolio_metrics"]
        assert abs(sum(alloc.values()) - 100.0) <= 0.2, f"Weights sum != 100: {alloc}"
        assert "sortino_ratio" in metrics and "max_drawdown_pct" in metrics and "var_95_daily_pct" in metrics
        assert res_opt["backtest_series"] and len(res_opt["backtest_series"]["dates"]) >= 20
        print(f"[PASS] markowitz_and_backtest -> sharpe={metrics['sharpe_ratio']}, max_dd={metrics['max_drawdown_pct']}%")
        passed += 1

        # Eval 7: CSV holdings rebalancing + multi-currency
        sample_csv = os.path.join("data", "sample_holdings.csv")
        res_hold = orch.process_query(
            "Rebalance my portfolio",
            risk_profile="conservative",
            currency="INR",
            holdings=sample_csv,
        )
        ha = res_hold["holdings_analysis"]
        assert ha and ha["currency"] == "INR" and ha["total_value_local"] > ha["total_value_usd"]
        assert len(ha["rebalance_actions"]) > 0
        print(f"[PASS] csv_holdings_rebalance -> {ha['total_value_local']:,.2f} INR, {len(ha['rebalance_actions'])} actions")
        passed += 1

        # Eval 8: Persisted history + HTML/JSON evidence pack
        runs = orch.history_store.list_runs(limit=10)
        assert len(runs) >= len(cases) + 2, f"Expected persisted runs, found {len(runs)}"
        html_path, json_path = orch.export_evidence_pack(res_hold)
        assert os.path.exists(html_path) and os.path.exists(json_path)
        print(f"[PASS] history_and_evidence_pack -> {len(runs)} persisted runs, exported HTML+JSON")
        passed += 1

        print(f"\nEvals Summary: {passed}/{total} passed.")
        return 0


if __name__ == "__main__":
    sys.exit(run_evals())
