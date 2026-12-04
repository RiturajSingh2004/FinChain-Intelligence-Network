#!/usr/bin/env python3
"""
FinChain Intelligence Network (FIN) - Gradio Web Interface v0.4

Interactive multi-agent dashboard featuring:
- Executive synthesis & Trust Layer verification badges
- Multi-currency reporting (USD, INR, EUR, GBP)
- CSV portfolio upload for concentration & rebalancing analysis
- Interactive Plotly Allocation / DeFi TVL & Historical Backtest/Drawdown charts
- One-click HTML + JSON Evidence Pack export
- Persisted read-only Research History tab
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config import initialize_fin_network as _bootstrap_network
from config import load_config
from fin.orchestrator import FinChainOrchestrator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("fin.gradio_interface")

_ORCHESTRATOR: Optional[FinChainOrchestrator] = None


def initialize_fin_network(config: Optional[Dict[str, Any]] = None) -> FinChainOrchestrator:
    """Return a cached FinChainOrchestrator initialized with all 5 agents."""
    global _ORCHESTRATOR
    if _ORCHESTRATOR is None or config is not None:
        cfg = config if config is not None else load_config("config/default_config.yaml")
        _ORCHESTRATOR = _bootstrap_network(cfg)
    return _ORCHESTRATOR


def build_analytics_chart(response: Dict[str, Any]) -> Optional[go.Figure]:
    """Build primary Plotly figure (Markowitz allocation or DeFi TVL)."""
    if response.get("portfolio_allocation"):
        alloc = response["portfolio_allocation"]
        metrics = response.get("portfolio_metrics") or {}
        labels = [k.replace("_", " ").title() for k in alloc.keys()]
        values = list(alloc.values())
        subtitle = ""
        if metrics:
            subtitle = (
                f"<br><sup>Return: {metrics.get('expected_annual_return_pct')}% | "
                f"Vol: {metrics.get('annualized_volatility_pct')}% | "
                f"Sharpe: {metrics.get('sharpe_ratio')} | Sortino: {metrics.get('sortino_ratio')} | "
                f"MaxDD: {metrics.get('max_drawdown_pct')}%</sup>"
            )
        fig = go.Figure(
            data=[go.Pie(labels=labels, values=values, hole=0.42, textinfo="label+percent")]
        )
        fig.update_layout(
            title=f"Markowitz Optimal Portfolio Allocation{subtitle}",
            height=420,
            margin=dict(t=75, b=20, l=20, r=20),
        )
        return fig

    if response.get("defi_tvl_data"):
        tvl = response["defi_tvl_data"]
        fig = go.Figure(
            data=[
                go.Bar(
                    x=list(tvl.keys()),
                    y=list(tvl.values()),
                    text=[f"${v:.2f}B" for v in tvl.values()],
                    textposition="auto",
                )
            ]
        )
        fig.update_layout(
            title="Live DeFi Protocol TVL (USD Billions)",
            xaxis_title="Protocol",
            yaxis_title="TVL ($B)",
            height=420,
            margin=dict(t=60, b=40, l=40, r=20),
        )
        return fig

    return None


def build_backtest_chart(response: Dict[str, Any]) -> Optional[go.Figure]:
    """Build a 2-row Plotly cumulative growth & drawdown backtest chart."""
    bt = response.get("backtest_series")
    if not bt or not bt.get("dates"):
        return None

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        row_heights=[0.65, 0.35],
        subplot_titles=("Cumulative Growth of $1", "Drawdown (%)"),
    )
    fig.add_trace(
        go.Scatter(x=bt["dates"], y=bt["cumulative_growth"], mode="lines", name="Portfolio Growth"),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=bt["dates"],
            y=bt["drawdown_pct"],
            mode="lines",
            fill="tozeroy",
            name="Drawdown %",
            line=dict(color="#ef4444"),
        ),
        row=2,
        col=1,
    )
    fig.update_layout(
        title="Historical Portfolio Backtest & Drawdown",
        height=440,
        margin=dict(t=65, b=30, l=45, r=20),
        showlegend=False,
    )
    return fig


def format_response_html(response: Dict[str, Any]) -> str:
    """Render orchestrator output as clean HTML with Trust Layer badge and holdings diff."""
    agents = ", ".join(a.replace("_", " ").title() for a in response.get("agents_consulted", []))
    mode = response.get("execution_trace", {}).get("mode", "tool_autonomous")
    duration = response.get("execution_trace", {}).get("total_duration_ms", 0)
    trust = response.get("trust_report", {})
    ver_level = trust.get("verification_level", "unknown")

    parts = [
        "<div style='font-family: system-ui, -apple-system, sans-serif; line-height: 1.55;'>",
        "<h2>FinChain Intelligence Network Analysis</h2>",
        (
            f"<p><strong>Run ID:</strong> <code>{response.get('run_id', 'N/A')}</code> &nbsp;|&nbsp; "
            f"<strong>Trust:</strong> <code>{ver_level}</code> ({trust.get('live_tool_calls', 0)}/{trust.get('total_tool_calls', 0)} live) &nbsp;|&nbsp; "
            f"<strong>Mode:</strong> <code>{mode}</code> &nbsp;|&nbsp; "
            f"<strong>Currency:</strong> {response.get('currency', 'USD')} &nbsp;|&nbsp; "
            f"<strong>Confidence:</strong> {response.get('confidence', 0.0):.0%} &nbsp;|&nbsp; "
            f"<strong>Latency:</strong> {duration} ms</p>"
        ),
        f"<p><strong>Agents Consulted:</strong> {agents}</p>",
    ]

    if response.get("executive_summary"):
        parts.append(
            "<div style='background:#f0f4ff; border-left:4px solid #3b82f6; padding:12px 16px; border-radius:6px; margin:12px 0;'>"
            f"<strong>Executive Synthesis:</strong> {response['executive_summary']}"
            "</div>"
        )

    if response.get("alerts"):
        parts.append(
            "<div style='background:#fff4ed; border-left:4px solid #f97316; padding:10px 16px; border-radius:6px; margin:12px 0;'>"
            "<strong>Alerts:</strong><ul>"
            + "".join(f"<li>{a}</li>" for a in response["alerts"])
            + "</ul></div>"
        )

    ha = response.get("holdings_analysis")
    if ha and not ha.get("error"):
        rows_html = "".join(
            f"<tr><td>{a['asset_class'].replace('_', ' ').title()}</td><td><strong>{a['action']}</strong></td>"
            f"<td>{a['current_pct']}%</td><td>{a['target_pct']}%</td>"
            f"<td>{a['amount_local']:,.2f} {a['currency']}</td></tr>"
            for a in ha.get("rebalance_actions", [])
        )
        parts.append(
            "<div style='background:#f0fdf4; border-left:4px solid #16a34a; padding:12px 16px; border-radius:6px; margin:12px 0;'>"
            f"<strong>Uploaded Portfolio Rebalancing</strong> — Total: <strong>{ha['total_value_local']:,.2f} {ha['currency']}</strong> "
            f"| Concentration Risk: <strong>{ha['concentration_risk'].upper()}</strong> (HHI={ha['hhi_concentration']})"
            "<table style='width:100%; border-collapse:collapse; margin-top:8px;'>"
            "<tr><th align='left'>Asset Class</th><th align='left'>Action</th><th align='left'>Current</th><th align='left'>Target</th><th align='left'>Amount</th></tr>"
            f"{rows_html}</table></div>"
        )

    parts.append("<h3>Key Insights</h3><ul>")
    for item in response.get("insights", []):
        src = item["source"].replace("_", " ").title()
        parts.append(f"<li><strong>{src}:</strong> {item['content']}</li>")
    parts.append("</ul>")

    parts.append("<h3>Actionable Recommendations</h3><ul>")
    for rec in response.get("recommendations", []):
        src = rec["source"].replace("_", " ").title()
        parts.append(f"<li><strong>{src}:</strong> {rec['content']}</li>")
    parts.append("</ul></div>")
    return "".join(parts)


def format_trust_markdown(response: Dict[str, Any]) -> str:
    """Format Trust Layer data lineage and limitations as Markdown."""
    trust = response.get("trust_report", {})
    lines = [
        f"### Trust Layer Verification: `{trust.get('verification_level', 'unknown')}`",
        f"- **Live Tool Calls:** `{trust.get('live_tool_calls', 0)}` / `{trust.get('total_tool_calls', 0)}`",
        f"- **Fallback Tool Calls:** `{trust.get('fallback_tool_calls', 0)}`",
        "\n### Data Lineage",
        "| Agent | Tool | Source | Status | Latency |",
        "|---|---|---|---|---|",
    ]
    for row in trust.get("data_lineage", []):
        lines.append(
            f"| `{row['agent']}` | `{row['tool']}` | `{row['source']}` | `{row['status']}` | {row['duration_ms']} ms |"
        )
    lines.append("\n### Explicit Limitations & Disclaimers")
    for lim in trust.get("limitations", []):
        lines.append(f"- {lim}")
    return "\n".join(lines)


def format_trace_markdown(response: Dict[str, Any]) -> str:
    """Format the full agentic planning, handoff, and tool-calling trace as Markdown."""
    trace = response.get("execution_trace", {})
    planner = trace.get("planner", {})
    lines = [
        f"### Supervisor Plan (`{planner.get('planner', 'N/A')}`)",
        f"- **Rationale:** {planner.get('rationale', 'N/A')}",
        f"- **Total Latency:** `{trace.get('total_duration_ms', 0)} ms`",
    ]
    handoffs = trace.get("handoffs") or []
    if handoffs:
        lines.append("\n### Autonomous Cross-Agent Handoffs")
        for ho in handoffs:
            lines.append(f"- Handed off to **`{ho['target_agent']}`**: {ho['reason']}")

    lines.append("\n### Specialist Agent Traces & Live Tool Calls")
    for agent_name, atrace in trace.get("agents", {}).items():
        lines.append(f"\n#### `{agent_name}` (mode: `{atrace.get('mode')}`, confidence: `{atrace.get('confidence')}`)")
        for step in atrace.get("reasoning_steps", []):
            lines.append(f"- {step}")
        for tc in atrace.get("tool_calls", []):
            icon = "OK" if tc.get("success") else "ERR"
            lines.append(
                f"- Tool **`{tc['tool_name']}`** `{tc.get('arguments')}` -> `{icon}` ({tc.get('duration_ms')} ms)"
            )
    return "\n".join(lines)


def format_history_markdown(orchestrator: FinChainOrchestrator) -> str:
    """Render persisted read-only research runs as a Markdown table."""
    if not orchestrator.history_store:
        return "_Research history persistence is disabled._"
    runs = orchestrator.history_store.list_runs(limit=20)
    if not runs:
        return "_No persisted research runs yet._"
    lines = [
        "### Persisted Read-Only Research History",
        "| Run ID | Timestamp (UTC) | Currency | Trust | Confidence | Query |",
        "|---|---|---|---|---|---|",
    ]
    for r in runs:
        q_short = (r["query"][:65] + "...") if len(r["query"]) > 65 else r["query"]
        lines.append(
            f"| `{r['run_id']}` | {r['timestamp'][:19]} | {r['currency']} | `{r['verification_level']}` | {r['confidence']:.0%} | {q_short} |"
        )
    return "\n".join(lines)


def process_query(query: str, risk_profile: str = "Not specified") -> Tuple[str, str]:
    """Simple helper returning (html_response, raw_json)."""
    if not query or not query.strip():
        return "<p>Please enter a query.</p>", json.dumps({"error": "Empty query"}, indent=2)
    try:
        orchestrator = initialize_fin_network()
        response = orchestrator.process_query(query, risk_profile=risk_profile)
        return format_response_html(response), json.dumps(response, indent=2, default=str)
    except Exception as exc:
        logger.exception("Error processing query")
        return f"<div style='color:#b91c1c;'><strong>Error:</strong> {exc}</div>", json.dumps({"error": str(exc)}, indent=2)


def run_ui_query(
    query: str,
    risk_profile: str,
    currency: str = "USD",
    holdings_file: Optional[str] = None,
) -> Tuple[str, Optional[go.Figure], Optional[go.Figure], str, str, List[str], str, str]:
    """Gradio callback returning HTML, allocation/TVL plot, backtest plot, trust, trace, evidence files, history, and JSON."""
    orchestrator = initialize_fin_network()
    if not query or not query.strip():
        return (
            "<p>Please enter a query to analyze.</p>",
            None,
            None,
            "_No trust audit yet._",
            "_No execution trace yet._",
            [],
            format_history_markdown(orchestrator),
            json.dumps({"error": "Empty query"}, indent=2),
        )
    try:
        response = orchestrator.process_query(
            query,
            risk_profile=risk_profile,
            currency=currency,
            holdings=holdings_file,
        )
        html_pack, json_pack = orchestrator.export_evidence_pack(response)
        return (
            format_response_html(response),
            build_analytics_chart(response),
            build_backtest_chart(response),
            format_trust_markdown(response),
            format_trace_markdown(response),
            [html_pack, json_pack],
            format_history_markdown(orchestrator),
            json.dumps(response, indent=2, default=str),
        )
    except Exception as exc:
        logger.exception("UI query failed")
        return (
            f"<div style='color:#b91c1c; padding:12px; border:1px solid #fca5a5;'><strong>Error:</strong> {exc}</div>",
            None,
            None,
            f"Error: {exc}",
            f"Error: {exc}",
            [],
            format_history_markdown(orchestrator),
            json.dumps({"error": str(exc)}, indent=2),
        )


def create_web_interface() -> gr.Blocks:
    """Create the Gradio Blocks web application."""
    orchestrator = initialize_fin_network()
    health = orchestrator.health_check()["orchestrator"]
    mode_badge = (
        f"LLM Agentic ReAct (`{health['llm']['provider']}/{health['llm']['model']}`)"
        if health["llm"]["available"]
        else "Autonomous Live-Tool Mode (set `OPENAI_API_KEY` or `GEMINI_API_KEY` in `.env` for LLM ReAct)"
    )

    with gr.Blocks(title="FinChain Intelligence Network v0.4") as interface:
        gr.Markdown(
            f"""
            # FinChain Intelligence Network (FIN) v0.4
            **Active Runtime:** {mode_badge}

            Multi-agent financial intelligence with live on-chain RPCs, DeFiLlama, CoinGecko, **yfinance** empirical
            Markowitz optimization & backtesting, CSV holdings rebalancing, Trust Layer lineage, and Evidence Packs.
            """
        )

        with gr.Row():
            with gr.Column(scale=2):
                query_input = gr.Textbox(
                    label="Query",
                    placeholder="e.g., Analyze Aave DeFi TVL, Ethereum gas, and optimize an aggressive portfolio",
                    lines=3,
                )
                with gr.Row():
                    risk_profile = gr.Radio(
                        ["Not specified", "Conservative", "Moderate", "Aggressive"],
                        label="Investment Risk Profile",
                        value="Not specified",
                    )
                    currency = gr.Dropdown(
                        ["USD", "INR", "EUR", "GBP", "SGD", "JPY"],
                        label="Reporting Currency",
                        value="USD",
                    )
                holdings_upload = gr.File(
                    label="Optional: Upload Holdings CSV (columns: symbol, asset_class, value_usd)",
                    file_types=[".csv"],
                    type="filepath",
                )
                submit_btn = gr.Button("Run Multi-Agent Analysis", variant="primary")

            with gr.Column(scale=1):
                gr.Examples(
                    examples=[
                        ["Analyze Ethereum network gas and smart contract security risks in DeFi"],
                        ["Compare Aave and Uniswap TVL and evaluate an aggressive portfolio allocation"],
                        ["What are EU MiCA and India PMLA regulatory requirements for launching a DeFi platform?"],
                        ["Track latest fintech trends in embedded finance and real-time payment rails"],
                        ["Optimize a conservative multi-asset portfolio and analyze BTC momentum"],
                    ],
                    inputs=query_input,
                )

        with gr.Tabs():
            with gr.Tab("Analysis & Charts"):
                html_output = gr.HTML()
                with gr.Row():
                    chart_output = gr.Plot(label="Portfolio Allocation / DeFi TVL")
                    backtest_output = gr.Plot(label="Historical Backtest & Drawdown")
                evidence_files = gr.Files(label="Exported Evidence Pack (HTML + JSON)")
            with gr.Tab("Trust & Data Lineage"):
                trust_output = gr.Markdown()
            with gr.Tab("Agentic Execution Trace"):
                trace_output = gr.Markdown()
            with gr.Tab("Research History"):
                history_output = gr.Markdown(value=format_history_markdown(orchestrator))
            with gr.Tab("Raw JSON"):
                json_output = gr.Code(language="json")

        submit_btn.click(
            fn=run_ui_query,
            inputs=[query_input, risk_profile, currency, holdings_upload],
            outputs=[
                html_output,
                chart_output,
                backtest_output,
                trust_output,
                trace_output,
                evidence_files,
                history_output,
                json_output,
            ],
        )

    return interface


def main() -> None:
    parser = argparse.ArgumentParser(description="FinChain Intelligence Network Web Interface")
    parser.add_argument("--host", type=str, default=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("GRADIO_SERVER_PORT", "7860")))
    parser.add_argument(
        "--share",
        action="store_true",
        default=os.environ.get("GRADIO_SHARE", "false").lower() == "true",
    )
    args = parser.parse_args()

    # Ensure local startup healthcheck bypasses any system HTTP proxy
    no_proxy = os.environ.get("NO_PROXY", "")
    for local_host in ("127.0.0.1", "localhost"):
        if local_host not in no_proxy:
            no_proxy = f"{no_proxy},{local_host}" if no_proxy else local_host
    os.environ["NO_PROXY"] = no_proxy
    os.environ["no_proxy"] = no_proxy

    interface = create_web_interface()
    interface.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
