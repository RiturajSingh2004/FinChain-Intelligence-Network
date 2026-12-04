"""
FinTech Navigator Agent - Autonomous fintech trends, live news, payment rails,
and financial API intelligence agent.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fin.base_agent import BaseAgent
from fin.data_integration import DataIntegrationManager
from fin.llm import LLMClient


class FinTechNavigator(BaseAgent):
    """
    Autonomous agent specializing in:
    1. Live financial & crypto news monitoring and sentiment/impact interpretation
    2. FinTech sector growth trends (embedded finance, real-time payments, open banking, DeFi)
    3. Payment rail architecture & financial API orchestration guidance
    4. Regional fintech regulatory updates
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        name: str = "fintech_navigator",
        description: str = "Tracks live fintech news, market trends, payment systems, and financial APIs",
        seed: Optional[str] = None,
        data_manager: Optional[DataIntegrationManager] = None,
        llm_client: Optional[LLMClient] = None,
    ):
        if isinstance(config, str):
            name = config
            config = None

        self.fintech_trends: Dict[str, Dict[str, Any]] = {}
        self.regulatory_updates: Dict[str, Dict[str, Any]] = {}
        self.payment_systems: Dict[str, Dict[str, Any]] = {}
        self.financial_apis: Dict[str, Dict[str, Any]] = {}
        self.last_updated = datetime.now(timezone.utc)

        super().__init__(
            name=name,
            description=description,
            config=config,
            data_manager=data_manager or DataIntegrationManager(),
            llm_client=llm_client,
            seed=seed,
        )

    def _initialize_agent(self) -> None:
        super()._initialize_agent()
        self._load_domain_knowledge()
        self._register_tools()

    def _load_domain_knowledge(self) -> None:
        self.fintech_trends = {
            "embedded_finance": {
                "growth_rate": 0.26,
                "market_size": 92_000_000_000,
                "key_players": ["Stripe", "Plaid", "Adyen", "Marqeta"],
                "maturity": "growing",
            },
            "decentralized_finance": {
                "growth_rate": 0.21,
                "market_size": 110_000_000_000,
                "key_players": ["Aave", "Uniswap", "MakerDAO/Sky", "Lido"],
                "maturity": "emerging",
            },
            "real_world_assets": {
                "growth_rate": 0.45,
                "market_size": 18_000_000_000,
                "key_players": ["BlackRock BUIDL", "Ondo", "Franklin Templeton", "Centrifuge"],
                "maturity": "emerging",
            },
            "buy_now_pay_later": {
                "growth_rate": 0.18,
                "market_size": 160_000_000_000,
                "key_players": ["Klarna", "Affirm", "PayPal"],
                "maturity": "maturing",
            },
        }
        self.regulatory_updates = {
            "eu_digital_finance_package": {
                "region": "Europe",
                "status": "implemented",
                "impact": "high",
                "summary": "MiCA crypto-asset licensing and DORA operational resilience standards across EU member states.",
            },
            "us_stablecoin_and_payments": {
                "region": "United States",
                "status": "evolving",
                "impact": "high",
                "summary": "FedNow real-time payment expansion and federal stablecoin reserve & issuer supervision proposals.",
            },
            "uk_open_banking": {
                "region": "United Kingdom",
                "status": "implemented",
                "impact": "high",
                "summary": "Mandatory Open Banking APIs and FCA Consumer Duty / crypto financial promotion rules.",
            },
            "india_dpi_upi": {
                "region": "India",
                "status": "implemented",
                "impact": "high",
                "summary": "UPI real-time rails, Account Aggregator framework, and RBI/FIU-IND digital finance oversight.",
            },
        }
        self.payment_systems = {
            "real_time_payments": {
                "adoption_rate": 0.72,
                "regions": ["US (FedNow/RTP)", "EU (SEPA Instant)", "UK (FPS)", "India (UPI)", "Brazil (Pix)"],
                "key_technologies": ["ISO 20022", "API connectivity", "Tokenized accounts"],
                "integration_complexity": "medium",
            },
            "stablecoin_rails": {
                "adoption_rate": 0.18,
                "regions": ["Global", "LATAM", "APAC", "US/EU Institutional"],
                "key_technologies": ["USDC/EURC", "Layer 2 settlement", "Programmable compliance"],
                "integration_complexity": "medium",
            },
            "mobile_wallets": {
                "adoption_rate": 0.82,
                "regions": ["Global", "APAC", "North America", "Europe"],
                "key_technologies": ["NFC", "QR codes", "Biometric tokenization"],
                "integration_complexity": "low",
            },
        }
        self.financial_apis = {
            "open_banking": {
                "standards": ["UK Open Banking", "Berlin Group", "FDX", "India Account Aggregator"],
                "data_access": ["Account information", "Payment initiation", "Cashflow underwriting"],
                "security": "OAuth 2.0 + FAPI + mTLS",
                "market_penetration": "high",
            },
            "payment_processing": {
                "standards": ["ISO 20022", "ISO 8583", "EMV 3DS"],
                "data_access": ["Authorization", "Clearing & settlement", "Fraud scoring"],
                "security": "TLS 1.3 + PCI-DSS + Tokenization",
                "market_penetration": "high",
            },
            "financial_data": {
                "standards": ["FIX Protocol", "REST / WebSocket APIs"],
                "data_access": ["Real-time market feeds", "Portfolio analytics", "On-chain indexing"],
                "security": "API keys + HMAC + IP allowlisting",
                "market_penetration": "medium",
            },
        }

    def _register_tools(self) -> None:
        self.register_tool(
            name="get_financial_news",
            description="Fetch live financial and cryptocurrency news headlines matching a query.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search topic (e.g., fintech, payments, ethereum)"},
                    "limit": {"type": "integer", "default": 4},
                },
                "required": ["query"],
            },
            func=self.data_manager.news_data.get_financial_news,
            tags=["news", "fintech"],
        )
        self.register_tool(
            name="analyze_market_trend",
            description="Analyze a fintech market trend (embedded_finance, decentralized_finance, real_world_assets, buy_now_pay_later).",
            parameters={
                "type": "object",
                "properties": {"trend_name": {"type": "string"}},
                "required": ["trend_name"],
            },
            func=self.analyze_market_trend,
            tags=["fintech", "trends"],
        )
        self.register_tool(
            name="get_regulatory_impact",
            description="Retrieve regional fintech regulatory impact analysis (Europe, United States, United Kingdom, India).",
            parameters={
                "type": "object",
                "properties": {"region": {"type": "string"}},
                "required": ["region"],
            },
            func=self.get_regulatory_impact,
            tags=["fintech", "regulation"],
        )
        self.register_tool(
            name="compare_payment_systems",
            description="Compare modern payment rails (real_time_payments, stablecoin_rails, mobile_wallets).",
            parameters={"type": "object", "properties": {}},
            func=lambda: self.payment_systems,
            tags=["payments"],
        )

    async def _autonomous_execute(self, query: str, context: Dict[str, Any]) -> Dict[str, Any]:
        query_lower = query.lower()
        insights: List[str] = []
        recommendations: List[str] = []
        trends: List[Dict[str, Any]] = []
        reasoning_steps: List[str] = []

        tasks = []
        reasoning_steps.append("Fetching live fintech/crypto news relevant to user query.")
        tasks.append(self.call_tool("get_financial_news", query=query, limit=3))

        # Check specific trends
        matched_trends = [t for t in self.fintech_trends if t.replace("_", " ") in query_lower]
        if matched_trends:
            for t in matched_trends[:2]:
                reasoning_steps.append(f"Analyzing specific fintech trend `{t}`.")
                tasks.append(self.call_tool("analyze_market_trend", trend_name=t))
        elif any(w in query_lower for w in ("trend", "market", "growth", "fintech", "innovation", "rwa")):
            reasoning_steps.append("Evaluating top high-growth fintech sectors (embedded finance & RWAs).")
            tasks.append(self.call_tool("analyze_market_trend", trend_name="embedded_finance"))
            tasks.append(self.call_tool("analyze_market_trend", trend_name="real_world_assets"))

        if any(w in query_lower for w in ("payment", "transfer", "wallet", "upi", "rail", "settlement")):
            reasoning_steps.append("Comparing modern payment rails and settlement complexity.")
            tasks.append(self.call_tool("compare_payment_systems"))

        records = await asyncio.gather(*tasks)

        news_sentiment: Optional[Dict[str, Any]] = None
        for rec in records:
            if not rec.success:
                continue
            res = rec.result
            if rec.tool_name == "get_financial_news" and isinstance(res, list) and res:
                news_sentiment = self.data_manager.news_data.score_headline_sentiment(res)
                top_titles = [f"'{a['title']}' ({a['source']})" for a in res[:2] if a.get("title")]
                if top_titles:
                    insights.append(
                        f"Latest market news (sentiment: {news_sentiment['label'].upper()} {news_sentiment['score']:+.2f}): {'; '.join(top_titles)}."
                    )
            elif rec.tool_name == "analyze_market_trend" and isinstance(res, dict) and not res.get("error"):
                insights.append(
                    f"{res['trend'].replace('_', ' ').title()}: {res['growth_rate']:.0%} annual growth, ~${res['market_size'] / 1e9:.1f}B market ({res['maturity']}); leaders: {', '.join(res['key_players'])}."
                )
                trends.append(res)
                recommendations.extend(res.get("recommendations", [])[:1])
            elif rec.tool_name == "compare_payment_systems" and isinstance(res, dict):
                rtp = res["real_time_payments"]
                stb = res["stablecoin_rails"]
                insights.append(
                    f"Real-time payment rails ({rtp['adoption_rate']:.0%} adoption via ISO 20022) and stablecoin settlement ({stb['adoption_rate']:.0%}) are reshaping cross-border liquidity."
                )
                recommendations.append("Adopt ISO 20022-compliant real-time payment APIs alongside programmable stablecoin settlement options for cross-border corridors.")

        if any(w in query_lower for w in ("api", "open banking", "integration", "platform")):
            ob = self.financial_apis["open_banking"]
            insights.append(
                f"Open Banking APIs ({', '.join(ob['standards'])}) enforce {ob['security']} for secure account and payment orchestration."
            )
            recommendations.append("Architect financial integrations with FAPI-compliant OAuth 2.0 + mTLS and idempotent webhook processing.")

        if not insights:
            insights.append("Embedded finance (26% YoY) and tokenized Real-World Assets (45% YoY) lead institutional fintech adoption.")
            recommendations.append("Prioritize API-first open banking and real-time payment infrastructure for scalable market connectivity.")

        confidence = min(0.90, 0.45 + 0.12 * len(insights) + 0.06 * len(records))
        return {
            "insights": insights,
            "recommendations": list(dict.fromkeys(recommendations)),
            "trends": trends,
            "news_sentiment": news_sentiment,
            "confidence": round(confidence, 2),
            "mode": "tool_autonomous",
            "tool_calls": [r.to_dict() for r in records],
            "reasoning_steps": reasoning_steps,
        }

    def get_capabilities(self) -> List[str]:
        return [
            "Monitor live financial and crypto news headlines and market impact",
            "Analyze fintech growth trends (embedded finance, RWAs, DeFi, BNPL)",
            "Compare payment systems (ISO 20022 real-time rails, stablecoins, mobile wallets)",
            "Guide financial API orchestration and Open Banking security (FAPI/mTLS)",
            "Assess regional fintech regulatory landscapes",
        ]

    def analyze_market_trend(self, trend_name: str) -> Dict[str, Any]:
        trend_key = trend_name.lower().replace(" ", "_")
        trend_data = self.fintech_trends.get(trend_key)
        if not trend_data:
            return {
                "error": f"Trend {trend_name} not found in database",
                "available_trends": list(self.fintech_trends.keys()),
                "recommendations": ["Focus on verified high-momentum sectors such as embedded finance or RWAs"],
            }
        return {
            "trend": trend_name,
            "growth_rate": trend_data["growth_rate"],
            "market_size": trend_data["market_size"],
            "maturity": trend_data["maturity"],
            "key_players": trend_data["key_players"],
            "analysis": f"The {trend_name.replace('_', ' ')} market is {trend_data['maturity']} at {trend_data['growth_rate']:.0%} annual growth.",
            "recommendations": [
                "Build strategic partnerships with established API infrastructure providers"
                if trend_data["maturity"] == "growing"
                else "Position early with pilot allocations while monitoring regulatory clarity"
                if trend_data["maturity"] == "emerging"
                else "Differentiate on underwriting quality and unit economics in a maturing market"
            ],
        }

    def get_regulatory_impact(self, region: str) -> Dict[str, Any]:
        region_regs = {k: v for k, v in self.regulatory_updates.items() if v["region"].lower() == region.lower()}
        if not region_regs:
            return {
                "error": f"No regulations found for region {region}",
                "recommendations": ["Consult regional regulatory counsel"],
            }
        high_impact = [k for k, v in region_regs.items() if v["impact"] == "high"]
        return {
            "region": region,
            "total_regulations": len(region_regs),
            "high_impact_count": len(high_impact),
            "key_regulations": [k.replace("_", " ").title() for k in region_regs],
            "summaries": [v["summary"] for v in region_regs.values()],
            "recommendations": [
                f"Align product roadmap with {region} digital finance and licensing mandates."
            ],
        }
