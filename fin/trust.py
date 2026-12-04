"""
FinChain Intelligence Network (FIN) - Trust Layer, Research History & Evidence Pack

Inspired by evidence-first financial research workbenches:
1. TrustLayer: Tracks exact data lineage (live API vs. fallback vs. quantitative model)
   and surfaces explicit limitations & verification grades.
2. ResearchHistoryStore: Persists every multi-agent run as a read-only SQLite record.
3. EvidencePackExporter: Generates self-contained HTML + JSON audit bundles.
"""

from __future__ import annotations

import html
import json
import os
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple


LIVE_SOURCE_TAGS = {
    "live_rpc",
    "defillama_live",
    "coingecko_live",
    "yfinance_live",
    "yfinance_live + ridge_model",
    "coingecko_live + ridge_model",
    "cryptocompare_live",
    "newsapi_live",
    "fx_live",
}


class TrustLayer:
    """Evaluates data provenance, live-source coverage, and research caveats."""

    @staticmethod
    def build_report(response: Dict[str, Any]) -> Dict[str, Any]:
        trace = response.get("execution_trace", {})
        agents_trace = trace.get("agents", {})

        lineage: List[Dict[str, Any]] = []
        live_count = 0
        fallback_count = 0
        total_tools = 0

        for agent_name, atrace in agents_trace.items():
            for tc in atrace.get("tool_calls", []):
                total_tools += 1
                res = tc.get("result")
                source = "quantitative_or_catalog"
                if isinstance(res, dict):
                    source = str(res.get("source") or res.get("data_source") or "quantitative_or_catalog")
                elif isinstance(res, list) and res and isinstance(res[0], dict):
                    source = str(res[0].get("source") or "live_feed")

                is_live = any(tag in source for tag in ("live", "rpc", "coingecko", "defillama", "yfinance"))
                is_fallback = "fallback" in source or "unavailable" in source or not tc.get("success", True)

                if is_live and not is_fallback:
                    live_count += 1
                elif is_fallback:
                    fallback_count += 1

                lineage.append(
                    {
                        "agent": agent_name,
                        "tool": tc.get("tool_name"),
                        "source": source,
                        "status": "ok" if tc.get("success") else "error",
                        "duration_ms": tc.get("duration_ms", 0),
                    }
                )

        if total_tools == 0:
            verification_level = "no_tool_evidence"
        elif live_count > 0 and fallback_count == 0:
            verification_level = "high_live_verified"
        elif live_count > 0:
            verification_level = "mixed_live_and_fallback"
        elif fallback_count > 0:
            verification_level = "offline_or_fallback"
        else:
            verification_level = "deterministic_model_verified"

        limitations: List[str] = [
            "Outputs are for research and analytical intelligence only and do not constitute regulated investment or legal advice."
        ]
        if fallback_count > 0:
            limitations.append(
                f"{fallback_count} tool call(s) used cached/fallback estimates due to offline mode or upstream API unavailability."
            )
        if trace.get("mode") == "tool_autonomous":
            limitations.append(
                "Running in autonomous live-tool mode (no LLM API key configured); narrative synthesis uses deterministic templates."
            )

        return {
            "verification_level": verification_level,
            "total_tool_calls": total_tools,
            "live_tool_calls": live_count,
            "fallback_tool_calls": fallback_count,
            "data_lineage": lineage,
            "limitations": limitations,
            "audited_at": datetime.now(timezone.utc).isoformat(),
        }


class ResearchHistoryStore:
    """Append-only SQLite store for persisted, read-only multi-agent research runs."""

    def __init__(self, db_path: str = "data/research_history.db"):
        self.db_path = db_path
        parent = os.path.dirname(os.path.abspath(db_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS research_runs (
                    run_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    query TEXT NOT NULL,
                    risk_profile TEXT,
                    currency TEXT DEFAULT 'USD',
                    agents_consulted TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    verification_level TEXT NOT NULL,
                    response_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save_run(self, response: Dict[str, Any], risk_profile: Optional[str] = None) -> str:
        run_id = response.get("run_id") or f"run_{uuid.uuid4().hex[:10]}"
        response["run_id"] = run_id
        trust = response.get("trust_report", {})
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO research_runs
                (run_id, timestamp, query, risk_profile, currency, agents_consulted, confidence, verification_level, response_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    response.get("timestamp", datetime.now(timezone.utc).isoformat()),
                    response.get("query", ""),
                    risk_profile or "Not specified",
                    response.get("currency", "USD"),
                    json.dumps(response.get("agents_consulted", [])),
                    float(response.get("confidence", 0.0)),
                    str(trust.get("verification_level", "unknown")),
                    json.dumps(response, default=str),
                ),
            )
            conn.commit()
        return run_id

    def list_runs(self, limit: int = 25) -> List[Dict[str, Any]]:
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT run_id, timestamp, query, risk_profile, currency, agents_consulted, confidence, verification_level
                FROM research_runs
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "run_id": r["run_id"],
                "timestamp": r["timestamp"],
                "query": r["query"],
                "risk_profile": r["risk_profile"],
                "currency": r["currency"],
                "agents_consulted": json.loads(r["agents_consulted"]),
                "confidence": r["confidence"],
                "verification_level": r["verification_level"],
            }
            for r in rows
        ]

    def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        with closing(sqlite3.connect(self.db_path)) as conn:
            row = conn.execute(
                "SELECT response_json FROM research_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if not row:
            return None
        return json.loads(row[0])


class EvidencePackExporter:
    """Exports any multi-agent analysis as a self-contained HTML + JSON Evidence Pack."""

    def __init__(self, output_dir: str = "data/evidence_packs"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def export(self, response: Dict[str, Any]) -> Tuple[str, str]:
        """Write HTML and JSON evidence pack files and return (html_path, json_path)."""
        run_id = response.get("run_id") or f"run_{uuid.uuid4().hex[:10]}"
        json_path = os.path.join(self.output_dir, f"{run_id}_evidence.json")
        html_path = os.path.join(self.output_dir, f"{run_id}_evidence.html")

        with open(json_path, "w", encoding="utf-8") as jf:
            json.dump(response, jf, indent=2, default=str)

        html_doc = self._render_html(response, run_id)
        with open(html_path, "w", encoding="utf-8") as hf:
            hf.write(html_doc)

        return os.path.abspath(html_path), os.path.abspath(json_path)

    @staticmethod
    def _render_html(response: Dict[str, Any], run_id: str) -> str:
        esc = html.escape
        trust = response.get("trust_report", {})
        agents = ", ".join(response.get("agents_consulted", []))

        insights_li = "".join(
            f"<li><strong>{esc(str(i.get('source', '')))}:</strong> {esc(str(i.get('content', '')))}</li>"
            for i in response.get("insights", [])
        )
        recs_li = "".join(
            f"<li><strong>{esc(str(r.get('source', '')))}:</strong> {esc(str(r.get('content', '')))}</li>"
            for r in response.get("recommendations", [])
        )
        lineage_rows = "".join(
            f"<tr><td>{esc(str(row.get('agent')))}</td><td><code>{esc(str(row.get('tool')))}</code></td>"
            f"<td>{esc(str(row.get('source')))}</td><td>{esc(str(row.get('status')))}</td>"
            f"<td>{row.get('duration_ms', 0)} ms</td></tr>"
            for row in trust.get("data_lineage", [])
        )
        limits_li = "".join(f"<li>{esc(str(x))}</li>" for x in trust.get("limitations", []))

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>FIN Evidence Pack — {esc(run_id)}</title>
<style>
body {{ font-family: system-ui, -apple-system, sans-serif; max-width: 920px; margin: 32px auto; padding: 0 20px; color: #111827; line-height: 1.6; }}
h1, h2 {{ color: #0f172a; }}
.meta {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px 18px; margin-bottom: 20px; }}
.summary {{ background: #eff6ff; border-left: 4px solid #2563eb; padding: 14px 18px; border-radius: 6px; margin-bottom: 20px; }}
.trust {{ background: #f0fdf4; border-left: 4px solid #16a34a; padding: 14px 18px; border-radius: 6px; margin-bottom: 20px; }}
table {{ width: 100%; border-collapse: collapse; margin: 14px 0; font-size: 14px; }}
th, td {{ border: 1px solid #e2e8f0; padding: 8px 10px; text-align: left; }}
th {{ background: #f1f5f9; }}
</style>
</head>
<body>
<h1>FinChain Intelligence Network — Evidence Pack</h1>
<div class="meta">
  <strong>Run ID:</strong> <code>{esc(run_id)}</code><br/>
  <strong>Timestamp:</strong> {esc(str(response.get("timestamp", "")))}<br/>
  <strong>Query:</strong> {esc(str(response.get("query", "")))}<br/>
  <strong>Agents Consulted:</strong> {esc(agents)}<br/>
  <strong>Currency:</strong> {esc(str(response.get("currency", "USD")))} |
  <strong>Aggregate Confidence:</strong> {response.get("confidence", 0.0):.0%}
</div>
<div class="summary">
  <strong>Executive Summary:</strong> {esc(str(response.get("executive_summary", "")))}
</div>
<div class="trust">
  <strong>Trust Layer Verification:</strong> <code>{esc(str(trust.get("verification_level", "unknown")))}</code>
  ({trust.get("live_tool_calls", 0)} live / {trust.get("total_tool_calls", 0)} total tool calls)
  <ul>{limits_li}</ul>
</div>
<h2>Key Insights</h2>
<ul>{insights_li}</ul>
<h2>Recommendations</h2>
<ul>{recs_li}</ul>
<h2>Data Lineage & Tool Audit</h2>
<table>
  <thead><tr><th>Agent</th><th>Tool</th><th>Data Source</th><th>Status</th><th>Latency</th></tr></thead>
  <tbody>{lineage_rows}</tbody>
</table>
</body>
</html>"""
