#!/usr/bin/env python3
"""
FinChain Intelligence Network (FIN) - CLI Application

Provides single-shot and interactive terminal access to the multi-agent
FinChain Intelligence Network with multi-currency support, CSV holdings
rebalancing, Trust Layer lineage, and HTML/JSON Evidence Pack export.
"""

from __future__ import annotations

import argparse
import json
import logging
from typing import Any, Dict, Optional

from config import initialize_fin_network as _bootstrap_network
from config import load_config
from fin.orchestrator import FinChainOrchestrator


def setup_logging(level: str = "WARNING") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.WARNING),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def initialize_fin_network(config: Optional[Dict[str, Any]] = None) -> FinChainOrchestrator:
    return _bootstrap_network(config)


def format_response(response: Dict[str, Any], show_trace: bool = False) -> str:
    trust = response.get("trust_report", {})
    lines = [
        f"Run ID: {response.get('run_id', 'N/A')} | Currency: {response.get('currency', 'USD')}",
        f"Query: {response.get('query', 'N/A')}",
        f"Mode: {response.get('execution_trace', {}).get('mode', 'tool_autonomous')} | "
        f"Trust: {trust.get('verification_level', 'unknown')} ({trust.get('live_tool_calls', 0)}/{trust.get('total_tool_calls', 0)} live tools)",
        f"Agents Consulted: {', '.join(response.get('agents_consulted', []))}",
        f"Aggregate Confidence: {response.get('confidence', 0.0):.2f}",
    ]

    if response.get("executive_summary"):
        lines.extend(["", "Executive Summary:", f"  {response['executive_summary']}"])

    if response.get("insights"):
        lines.append("\nInsights:")
        for idx, insight in enumerate(response["insights"], 1):
            lines.append(f"  {idx}. [{insight['source']}] {insight['content']}")

    if response.get("recommendations"):
        lines.append("\nRecommendations:")
        for idx, rec in enumerate(response["recommendations"], 1):
            lines.append(f"  {idx}. [{rec['source']}] {rec['content']}")

    if response.get("alerts"):
        lines.append("\nAlerts:")
        for alert in response["alerts"]:
            lines.append(f"  ! {alert}")

    if response.get("portfolio_allocation"):
        lines.append("\nOptimized Portfolio Allocation:")
        for asset, pct in response["portfolio_allocation"].items():
            lines.append(f"  - {asset.replace('_', ' ').title()}: {pct}%")
        metrics = response.get("portfolio_metrics") or {}
        if metrics:
            lines.append(
                f"  Metrics: Return {metrics.get('expected_annual_return_pct')}% | "
                f"Vol {metrics.get('annualized_volatility_pct')}% | "
                f"Sharpe {metrics.get('sharpe_ratio')} | Sortino {metrics.get('sortino_ratio')} | "
                f"MaxDD {metrics.get('max_drawdown_pct')}% | 95% VaR {metrics.get('var_95_daily_pct')}%"
            )

    ha = response.get("holdings_analysis")
    if ha and not ha.get("error"):
        lines.append(
            f"\nHoldings Rebalancing ({ha['total_value_local']:,.2f} {ha['currency']}, "
            f"Concentration: {ha['concentration_risk'].upper()}, HHI={ha['hhi_concentration']}):"
        )
        for act in ha.get("rebalance_actions", []):
            lines.append(
                f"  - {act['action']} {act['asset_class'].replace('_', ' ').title()}: "
                f"{act['amount_local']:,.2f} {act['currency']} ({act['current_pct']}% -> {act['target_pct']}%)"
            )

    if show_trace:
        trace = response.get("execution_trace", {})
        lines.append(
            f"\nExecution Trace ({trace.get('total_duration_ms', 0)} ms | "
            f"Planner: {trace.get('planner', {}).get('planner', 'N/A')}):"
        )
        for agent_name, atrace in trace.get("agents", {}).items():
            lines.append(f"  * {agent_name} ({atrace.get('mode')}):")
            for tc in atrace.get("tool_calls", []):
                status = "OK" if tc.get("success") else "ERR"
                lines.append(
                    f"      - tool `{tc['tool_name']}`({tc.get('arguments')}) [{status}, {tc.get('duration_ms')}ms]"
                )

    return "\n".join(lines)


def process_user_query(
    orchestrator: FinChainOrchestrator,
    query: str,
    risk_profile: Optional[str] = None,
    currency: str = "USD",
    holdings_csv: Optional[str] = None,
    as_json: bool = False,
    show_trace: bool = False,
    export_pack: bool = False,
) -> None:
    response = orchestrator.process_query(
        query,
        risk_profile=risk_profile,
        currency=currency,
        holdings=holdings_csv,
    )
    if export_pack:
        html_path, json_path = orchestrator.export_evidence_pack(response)
        response["evidence_pack"] = {"html": html_path, "json": json_path}

    if as_json:
        print(json.dumps(response, indent=2, default=str))
    else:
        print("\n" + "=" * 80)
        print(format_response(response, show_trace=show_trace))
        if export_pack:
            print(f"\nEvidence Pack Exported:\n  HTML: {response['evidence_pack']['html']}\n  JSON: {response['evidence_pack']['json']}")
        print("=" * 80 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="FinChain Intelligence Network (FIN) CLI")
    parser.add_argument("--query", type=str, help="Single query to process")
    parser.add_argument(
        "--risk-profile",
        type=str,
        choices=["conservative", "moderate", "aggressive"],
        help="Optional investor risk profile",
    )
    parser.add_argument(
        "--currency",
        type=str,
        default="USD",
        choices=["USD", "INR", "EUR", "GBP", "SGD", "JPY"],
        help="Reporting currency (default: USD)",
    )
    parser.add_argument("--holdings-csv", type=str, help="Path to user holdings CSV for rebalancing analysis")
    parser.add_argument("--export-pack", action="store_true", help="Export HTML + JSON Evidence Pack")
    parser.add_argument("--config", type=str, default="config/default_config.yaml", help="Config YAML path")
    parser.add_argument("--offline", action="store_true", help="Disable live external API requests")
    parser.add_argument("--json", action="store_true", help="Print raw JSON response")
    parser.add_argument("--trace", action="store_true", help="Include agentic tool-call trace")
    parser.add_argument("--interactive", action="store_true", help="Run interactive REPL")
    parser.add_argument("--log-level", type=str, default="WARNING", help="Logging level")
    args = parser.parse_args()

    setup_logging(args.log_level)
    cfg = load_config(args.config) if args.config else {}
    if args.offline:
        cfg.setdefault("data_integration", {})["offline_mode"] = True

    orchestrator = initialize_fin_network(cfg)

    if not args.json:
        health = orchestrator.health_check()["orchestrator"]
        print("\nFinChain Intelligence Network (FIN) v0.4")
        print("=" * 60)
        print(f"Mode:   {health['mode']} (LLM: {health['llm'].get('provider')})")
        print(f"Agents: {', '.join(orchestrator.get_registered_agents())}")
        print("=" * 60 + "\n")

    if args.query:
        process_user_query(
            orchestrator,
            args.query,
            risk_profile=args.risk_profile,
            currency=args.currency,
            holdings_csv=args.holdings_csv,
            as_json=args.json,
            show_trace=args.trace,
            export_pack=args.export_pack,
        )

    if args.interactive or not args.query:
        print("Interactive Mode — type a query or 'exit' to quit.\n")
        while True:
            try:
                query = input("FIN > ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not query or query.lower() in ("exit", "quit", "q"):
                break
            process_user_query(
                orchestrator,
                query,
                risk_profile=args.risk_profile,
                currency=args.currency,
                holdings_csv=args.holdings_csv,
                as_json=args.json,
                show_trace=args.trace,
                export_pack=args.export_pack,
            )


if __name__ == "__main__":
    main()
