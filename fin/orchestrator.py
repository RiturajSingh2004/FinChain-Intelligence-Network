"""
FinChain Orchestrator - Autonomous Multi-Agent Supervisor for the
FinChain Intelligence Network (FIN).

Coordinates specialized agents through a 4-stage agentic workflow:
1. Plan: Decompose the query into agent assignments (LLM planner or intent router)
2. Execute: Dispatch sub-tasks concurrently to specialist agents
3. Handoff: Trigger cross-agent follow-ups when alerts or cross-domain risks emerge
4. Synthesize: Produce a unified executive summary, ranked insights, and full trace
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import inspect
import json
import logging
import re
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from .base_agent import BaseAgent
from .llm import LLMClient
from .trust import EvidencePackExporter, ResearchHistoryStore, TrustLayer


class OrchestratorRequest(BaseModel):
    """Structured request accepted by the orchestrator."""

    query: str
    risk_profile: Optional[str] = None
    context: Optional[Dict[str, Any]] = None
    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))


class OrchestratorResponse(BaseModel):
    """Structured response produced by the orchestrator."""

    query: str
    executive_summary: str = ""
    agents_consulted: List[str] = Field(default_factory=list)
    insights: List[Dict[str, Any]] = Field(default_factory=list)
    recommendations: List[Dict[str, Any]] = Field(default_factory=list)
    confidence: float = 0.0
    execution_trace: Dict[str, Any] = Field(default_factory=dict)
    additional_data: Optional[Dict[str, Any]] = None
    request_id: str = ""
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class FinChainOrchestrator:
    """
    Autonomous supervisor orchestrating all specialized agents in the
    FinChain Intelligence Network.
    """

    AGENT_KEYWORDS: Dict[str, List[str]] = {
        "blockchain_analyst": [
            "blockchain", "transaction", "smart contract", "contract", "wallet",
            "address", "block", "hash", "ethereum", "solana", "gas", "security",
            "vulnerability", "audit", "anomaly", "0x", "node", "on-chain",
        ],
        "crypto_economics": [
            "tokenomics", "token", "defi", "yield", "farming", "liquidity", "amm",
            "lending", "sustainability", "staking", "inflation", "supply", "tvl",
            "protocol", "uniswap", "aave", "curve", "lido", "valuation", "crypto",
        ],
        "fintech_navigator": [
            "fintech", "trend", "payment", "banking", "news", "innovation", "api",
            "open banking", "embedded finance", "bnpl", "upi", "rail", "rwa",
            "stablecoin", "settlement", "market movement",
        ],
        "ml_investment_strategist": [
            "investment", "invest", "predict", "forecast", "portfolio", "strategy",
            "risk", "return", "asset", "allocation", "recommend", "optimize",
            "balance", "diversify", "rebalance", "sharpe", "machine learning", "ml",
        ],
        "regulatory_compliance": [
            "regulation", "regulatory", "compliance", "legal", "law", "jurisdiction",
            "framework", "policy", "aml", "kyc", "gdpr", "sec", "mica", "dora",
            "pmla", "fiu", "rbi", "sebi", "license", "travel rule", "tax",
        ],
    }

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        llm_client: Optional[LLMClient] = None,
    ):
        self.logger = logging.getLogger("fin.orchestrator")
        self.config = config or {}
        self.orchestrator_id = f"fin://orchestrator/{uuid.uuid4().hex[:8]}"
        self.agents: Dict[str, BaseAgent] = {}
        self.conversation_history: List[Dict[str, Any]] = []
        self.agent_affinities: Dict[str, float] = defaultdict(float)
        self.llm_client = llm_client or LLMClient(self.config.get("llm", {}))
        self.enable_handoffs: bool = bool(self.config.get("enable_handoffs", True))
        self.persist_history: bool = bool(self.config.get("persist_history", True))
        self.history_store: Optional[ResearchHistoryStore] = (
            ResearchHistoryStore(self.config.get("history_db_path", "data/research_history.db"))
            if self.persist_history
            else None
        )
        self.evidence_exporter = EvidencePackExporter(
            self.config.get("evidence_pack_dir", "data/evidence_packs")
        )
        self.logger.info(
            "Initialized FinChainOrchestrator (%s, mode=%s)",
            self.orchestrator_id,
            "llm_agentic" if self.llm_client.is_available else "tool_autonomous",
        )

    def register_agent(self, agent: BaseAgent) -> None:
        """Register a specialized agent with the orchestrator."""
        self.agents[agent.name] = agent
        self.logger.info("Registered agent: %s", agent.name)

    def get_registered_agents(self) -> List[str]:
        """Return names of all registered agents."""
        return list(self.agents.keys())

    async def process_query_async(
        self,
        query: str,
        risk_profile: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
        currency: str = "USD",
        holdings: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Run the full multi-agent pipeline asynchronously:
        Plan -> Parallel Agent Execution -> Cross-Agent Handoffs -> Synthesis -> Trust & History.
        """
        started = time.perf_counter()
        query_timestamp = datetime.now(timezone.utc).isoformat()
        context = dict(context or {})
        currency_code = (currency or "USD").upper()
        context["currency"] = currency_code
        if holdings is not None:
            context["holdings"] = holdings

        if risk_profile and risk_profile.lower() != "not specified":
            full_query = f"{query} (Risk Profile: {risk_profile})"
            context["risk_profile"] = risk_profile.lower()
        else:
            full_query = query

        self.conversation_history.append(
            {"role": "user", "content": full_query, "timestamp": query_timestamp}
        )

        query_context = self._create_context(full_query)
        query_context.update(context)

        # Stage 1: Agentic Planning
        plan = await self._plan_execution(full_query, query_context)
        selected_agents = [step["agent"] for step in plan["steps"] if step["agent"] in self.agents]
        if not selected_agents:
            selected_agents = self._identify_relevant_agents(full_query)
            plan["steps"] = [{"agent": a, "subtask": full_query} for a in selected_agents]
        if holdings is not None and "ml_investment_strategist" in self.agents and "ml_investment_strategist" not in selected_agents:
            selected_agents.append("ml_investment_strategist")
            plan["steps"].append({"agent": "ml_investment_strategist", "subtask": full_query})

        self.logger.info("Dispatching query to agents: %s", ", ".join(selected_agents))

        # Stage 2: Concurrent Agent Execution
        request_id = str(uuid.uuid4())
        subtask_map = {s["agent"]: s.get("subtask", full_query) for s in plan["steps"]}
        agent_tasks = [
            self._query_agent(name, subtask_map.get(name, full_query), query_context, request_id)
            for name in selected_agents
        ]
        results = await asyncio.gather(*agent_tasks, return_exceptions=True)

        agent_responses: Dict[str, Dict[str, Any]] = {}
        for agent_name, result in zip(selected_agents, results):
            if isinstance(result, Exception):
                self.logger.error("Agent %s failed: %s", agent_name, result)
                agent_responses[agent_name] = {
                    "error": str(result),
                    "insights": [f"Agent {agent_name} encountered an error: {result}"],
                    "recommendations": ["Retry or verify external data connectivity."],
                    "confidence": 0.0,
                    "tool_calls": [],
                    "reasoning_steps": [],
                }
            else:
                agent_responses[agent_name] = result
                if "confidence" in result:
                    self.agent_affinities[agent_name] += float(result["confidence"]) * 0.1

        # Stage 3: Autonomous Cross-Agent Handoff (bounded to 1 follow-up round)
        handoffs: List[Dict[str, Any]] = []
        if self.enable_handoffs:
            handoff_targets = self._determine_handoffs(full_query, agent_responses)
            if handoff_targets:
                ho_tasks = []
                for target_agent, reason in handoff_targets:
                    handoff_ctx = {
                        **query_context,
                        "prior_findings": {
                            k: v.get("insights", [])[:2] for k, v in agent_responses.items()
                        },
                    }
                    handoffs.append({"target_agent": target_agent, "reason": reason})
                    ho_tasks.append(
                        self._query_agent(
                            target_agent,
                            f"{full_query} — Handoff focus: {reason}",
                            handoff_ctx,
                            request_id,
                        )
                    )
                ho_results = await asyncio.gather(*ho_tasks, return_exceptions=True)
                for (target_agent, _), ho_res in zip(handoff_targets, ho_results):
                    if not isinstance(ho_res, Exception):
                        agent_responses[target_agent] = ho_res

        # Stage 4: Multi-Agent Synthesis + Trust Layer + Persisted History
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        synthesized = await self._synthesize_responses(
            full_query, agent_responses, query_context, plan, handoffs, elapsed_ms
        )
        synthesized["currency"] = currency_code
        synthesized["trust_report"] = TrustLayer.build_report(synthesized)
        if self.history_store is not None:
            synthesized["run_id"] = self.history_store.save_run(synthesized, risk_profile=risk_profile)
        else:
            synthesized["run_id"] = f"run_{uuid.uuid4().hex[:10]}"

        self.conversation_history.append(
            {
                "role": "system",
                "content": synthesized.get("executive_summary", ""),
                "agents_consulted": synthesized["agents_consulted"],
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )
        return synthesized

    def process_query(
        self,
        query: str,
        risk_profile: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
        currency: str = "USD",
        holdings: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Synchronous wrapper safe inside or outside an active event loop."""
        try:
            asyncio.get_running_loop()
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(
                    asyncio.run,
                    self.process_query_async(
                        query, risk_profile=risk_profile, context=context, currency=currency, holdings=holdings
                    ),
                ).result()
        except RuntimeError:
            return asyncio.run(
                self.process_query_async(
                    query, risk_profile=risk_profile, context=context, currency=currency, holdings=holdings
                )
            )

    def export_evidence_pack(self, response: Dict[str, Any]) -> tuple[str, str]:
        """Export a run response into HTML and JSON evidence pack files."""
        return self.evidence_exporter.export(response)

    async def _plan_execution(self, query: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Plan which agents to invoke and what sub-task each owns."""
        if self.llm_client.is_available and self.agents:
            roster = [
                {
                    "name": name,
                    "description": getattr(agent, "description", ""),
                    "capabilities": agent.get_capabilities() if hasattr(agent, "get_capabilities") else [],
                }
                for name, agent in self.agents.items()
            ]
            prompt = (
                "You are the supervisor planner for the FinChain Intelligence Network.\n"
                "Select the 1 to 3 most relevant specialist agents for the user's query and assign each a focused subtask.\n"
                f"Available agents:\n{json.dumps(roster, indent=2)}\n\n"
                f"User Query: {query}\n"
                'Respond ONLY with JSON: {"rationale": "...", "steps": [{"agent": "agent_name", "subtask": "..."}]}'
            )
            try:
                msg = await self.llm_client.chat_with_tools(
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1,
                    json_mode=True,
                )
                parsed = BaseAgent._parse_llm_json(msg.content or "")
                # Parse raw JSON directly since planner schema differs from agent schema
                raw = (msg.content or "").strip()
                if raw.startswith("```"):
                    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
                data = json.loads(raw)
                steps = [
                    s for s in data.get("steps", []) if isinstance(s, dict) and s.get("agent") in self.agents
                ]
                if steps:
                    return {
                        "planner": "llm_supervisor",
                        "rationale": data.get("rationale", "LLM-planned multi-agent routing."),
                        "steps": steps[:3],
                    }
            except Exception as exc:
                self.logger.debug("LLM planner failed (%s); using deterministic router.", exc)

        relevant = self._identify_relevant_agents(query)
        return {
            "planner": "intent_router",
            "rationale": f"Routed by domain intent & entity matching to {', '.join(relevant)}.",
            "steps": [{"agent": a, "subtask": query} for a in relevant],
        }

    def _determine_handoffs(
        self, query: str, agent_responses: Dict[str, Dict[str, Any]]
    ) -> List[tuple[str, str]]:
        """Detect cross-domain signals warranting a follow-up specialist handoff."""
        handoffs: List[tuple[str, str]] = []
        # If blockchain_analyst flagged alerts and regulatory_compliance hasn't run yet
        ba = agent_responses.get("blockchain_analyst", {})
        if (
            ba.get("alerts")
            and "regulatory_compliance" in self.agents
            and "regulatory_compliance" not in agent_responses
            and any(k in query.lower() for k in ("defi", "launch", "platform", "token", "contract"))
        ):
            handoffs.append(
                (
                    "regulatory_compliance",
                    "BlockchainAnalyst flagged smart-contract/operational alerts; assess regulatory exposure.",
                )
            )
        return handoffs[:1]

    async def _query_agent(
        self,
        agent_name: str,
        query: str,
        context: Dict[str, Any],
        request_id: str,
    ) -> Dict[str, Any]:
        """Dispatch a query asynchronously to a registered agent."""
        agent = self.agents[agent_name]
        # Prefer async agentic execution on real BaseAgent subclasses; fall back to process_query for mocks
        if inspect.iscoroutinefunction(getattr(type(agent), "aprocess_query", None)):
            return await agent.aprocess_query(query, context)
        return await asyncio.to_thread(agent.process_query, query)

    def _create_context(self, query: str) -> Dict[str, Any]:
        recent = self.conversation_history[-10:]
        return {
            "recent_conversation": recent,
            "is_followup": len(self.conversation_history) > 1,
            "entities": self._extract_entities(query),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    def _extract_entities(self, text: str) -> Dict[str, List[str]]:
        text_lower = text.lower()
        entities: Dict[str, List[str]] = {
            "cryptocurrencies": [],
            "protocols": [],
            "regulations": [],
            "technologies": [],
            "addresses": re.findall(r"\b0x[a-fA-F0-9]{40}\b", text),
        }
        for c in ("bitcoin", "ethereum", "solana", "cardano", "avalanche", "chainlink", "polygon"):
            if re.search(rf"\b{c}\b", text_lower):
                entities["cryptocurrencies"].append(c.title())
        for p in ("uniswap", "aave", "compound", "curve", "lido", "makerdao", "stripe", "plaid"):
            if re.search(rf"\b{p}\b", text_lower):
                entities["protocols"].append(p.title())
        for r in ("mica", "dora", "gdpr", "kyc", "aml", "sec", "pmla", "dpdp", "mifid", "fatf"):
            if re.search(rf"\b{r}\b", text_lower):
                entities["regulations"].append(r.upper())
        for t in ("blockchain", "defi", "smart contract", "open banking", "real-time payments", "rwa"):
            if re.search(rf"\b{re.escape(t)}\b", text_lower):
                entities["technologies"].append(t.title())
        return entities

    def _identify_relevant_agents(self, query: str) -> List[str]:
        """Score registered agents by keyword/entity overlap and select the most relevant."""
        query_lower = query.lower()
        scored: List[tuple[str, int]] = []

        for agent_name, keywords in self.AGENT_KEYWORDS.items():
            if agent_name in self.agents:
                hits = sum(1 for kw in keywords if kw in query_lower)
                if hits > 0:
                    scored.append((agent_name, hits))

        scored.sort(key=lambda x: (x[1], self.agent_affinities[x[0]]), reverse=True)
        selected = [name for name, _ in scored[:3]]

        if not selected:
            return list(self.agents.keys())[:3]
        return selected

    async def _synthesize_responses(
        self,
        query: str,
        agent_responses: Dict[str, Dict[str, Any]],
        context: Dict[str, Any],
        plan: Dict[str, Any],
        handoffs: List[Dict[str, Any]],
        elapsed_ms: float,
    ) -> Dict[str, Any]:
        """Combine specialist outputs into a unified response with executive summary & trace."""
        synthesized: Dict[str, Any] = {
            "query": query,
            "executive_summary": "",
            "agents_consulted": list(agent_responses.keys()),
            "insights": [],
            "recommendations": [],
            "confidence": 0.0,
            "entities": context.get("entities", {}),
            "portfolio_allocation": None,
            "portfolio_metrics": None,
            "backtest_series": None,
            "holdings_analysis": None,
            "defi_tvl_data": None,
            "news_sentiment": None,
            "alerts": [],
            "risks": [],
            "execution_trace": {
                "planner": plan,
                "handoffs": handoffs,
                "total_duration_ms": elapsed_ms,
                "mode": "llm_agentic" if self.llm_client.is_available else "tool_autonomous",
                "agents": {},
            },
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        seen_insights: List[str] = []
        seen_recs: List[str] = []
        total_weight = 0.0
        weighted_conf = 0.0

        for agent_name, resp in agent_responses.items():
            if not isinstance(resp, dict):
                continue

            if resp.get("portfolio_allocation") and not synthesized["portfolio_allocation"]:
                synthesized["portfolio_allocation"] = resp["portfolio_allocation"]
            if resp.get("portfolio_metrics") and not synthesized["portfolio_metrics"]:
                synthesized["portfolio_metrics"] = resp["portfolio_metrics"]
            if resp.get("backtest_series") and not synthesized["backtest_series"]:
                synthesized["backtest_series"] = resp["backtest_series"]
            if resp.get("holdings_analysis") and not synthesized["holdings_analysis"]:
                synthesized["holdings_analysis"] = resp["holdings_analysis"]
            if resp.get("defi_tvl_data") and not synthesized["defi_tvl_data"]:
                synthesized["defi_tvl_data"] = resp["defi_tvl_data"]
            if resp.get("news_sentiment") and not synthesized["news_sentiment"]:
                synthesized["news_sentiment"] = resp["news_sentiment"]
            if resp.get("alerts"):
                synthesized["alerts"].extend(resp["alerts"])
            if resp.get("risks"):
                synthesized["risks"].extend(resp["risks"])

            synthesized["execution_trace"]["agents"][agent_name] = {
                "mode": resp.get("mode", "tool_autonomous"),
                "confidence": resp.get("confidence", 0.0),
                "reasoning_steps": resp.get("reasoning_steps", []),
                "tool_calls": resp.get("tool_calls", []),
            }

            for insight in resp.get("insights", []):
                text = str(insight)
                if not any(self._text_similarity(text, s) > 0.8 for s in seen_insights):
                    seen_insights.append(text)
                    synthesized["insights"].append(
                        {
                            "content": text,
                            "source": agent_name,
                            "relevance": round(self._calculate_relevance(text, query), 3),
                        }
                    )

            for rec in resp.get("recommendations", []):
                text = str(rec)
                if not any(self._text_similarity(text, s) > 0.8 for s in seen_recs):
                    seen_recs.append(text)
                    synthesized["recommendations"].append(
                        {
                            "content": text,
                            "source": agent_name,
                            "relevance": round(self._calculate_relevance(text, query), 3),
                        }
                    )

            if "confidence" in resp:
                w = 1.0 + self.agent_affinities.get(agent_name, 0.0)
                weighted_conf += float(resp["confidence"]) * w
                total_weight += w

        if total_weight > 0:
            synthesized["confidence"] = round(min(1.0, max(0.0, weighted_conf / total_weight)), 2)

        synthesized["insights"].sort(key=lambda x: x["relevance"], reverse=True)
        synthesized["recommendations"].sort(key=lambda x: x["relevance"], reverse=True)
        synthesized["executive_summary"] = await self._build_executive_summary(query, synthesized)
        return synthesized

    async def _build_executive_summary(self, query: str, synthesized: Dict[str, Any]) -> str:
        """Generate a concise executive summary (LLM-assisted if available, else structured)."""
        if self.llm_client.is_available and synthesized["insights"]:
            try:
                brief_payload = {
                    "query": query,
                    "agents": synthesized["agents_consulted"],
                    "top_insights": [i["content"] for i in synthesized["insights"][:6]],
                    "top_recommendations": [r["content"] for r in synthesized["recommendations"][:4]],
                    "alerts": synthesized["alerts"][:3],
                }
                msg = await self.llm_client.chat_with_tools(
                    messages=[
                        {
                            "role": "system",
                            "content": "You are the Chief Intelligence Officer of FinChain. Write a crisp 2-3 sentence executive synthesis grounded strictly in the provided multi-agent findings.",
                        },
                        {"role": "user", "content": json.dumps(brief_payload)},
                    ],
                    temperature=0.2,
                )
                if msg.content:
                    return msg.content.strip()
            except Exception as exc:
                self.logger.debug("LLM executive summary failed: %s", exc)

        agents_str = ", ".join(a.replace("_", " ").title() for a in synthesized["agents_consulted"])
        lead_insight = synthesized["insights"][0]["content"] if synthesized["insights"] else "Analysis completed."
        lead_rec = (
            synthesized["recommendations"][0]["content"]
            if synthesized["recommendations"]
            else "Review specialist insights below."
        )
        return (
            f"Consulted {len(synthesized['agents_consulted'])} specialist agent(s) ({agents_str}) "
            f"with {synthesized['confidence']:.0%} aggregate confidence. "
            f"Key finding: {lead_insight} Priority action: {lead_rec}"
        )

    @staticmethod
    def _text_similarity(text1: str, text2: str) -> float:
        w1 = set(re.findall(r"\b\w+\b", text1.lower()))
        w2 = set(re.findall(r"\b\w+\b", text2.lower()))
        if not w1 or not w2:
            return 0.0
        return len(w1 & w2) / len(w1 | w2)

    @staticmethod
    def _calculate_relevance(text: str, query: str) -> float:
        qw = set(re.findall(r"\b\w+\b", query.lower()))
        tw = set(re.findall(r"\b\w+\b", text.lower()))
        if not qw or not tw:
            return 0.5
        return len(qw & tw) / len(qw)

    def health_check(self) -> Dict[str, Any]:
        """Return health status of the orchestrator and all registered agents."""
        return {
            "orchestrator": {
                "status": "healthy",
                "orchestrator_id": self.orchestrator_id,
                "agent_count": len(self.agents),
                "mode": "llm_agentic" if self.llm_client.is_available else "tool_autonomous",
                "llm": self.llm_client.provider_info(),
            },
            "agents": {name: agent.health_check() for name, agent in self.agents.items()},
        }
