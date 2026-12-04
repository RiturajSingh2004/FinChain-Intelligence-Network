"""
Base Agent Module - Foundation for all autonomous specialized agents in the
FinChain Intelligence Network (FIN).

Supports:
- Native LLM ReAct tool-calling loop (when an LLM API key is configured)
- Autonomous live-tool planning & execution loop (out of the box, zero API keys required)
- Full observability (tool call records, reasoning steps, latency)
- Clean async & sync interfaces
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import re
import uuid
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from .llm import LLMClient
from .tools import AgentTool, ToolCallRecord, make_tool


class QueryRequest(BaseModel):
    """Structured request sent to an agent."""

    query: str
    context: Optional[Dict[str, Any]] = None
    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class QueryResponse(BaseModel):
    """Structured response returned by an agent."""

    agent: str = ""
    insights: List[str] = Field(default_factory=list)
    recommendations: List[str] = Field(default_factory=list)
    confidence: float = 0.0
    mode: str = "tool_autonomous"
    tool_calls: List[Dict[str, Any]] = Field(default_factory=list)
    reasoning_steps: List[str] = Field(default_factory=list)
    additional_data: Optional[Dict[str, Any]] = None
    request_id: str = ""


class BaseAgent(ABC):
    """
    Abstract base class for all FinChain Intelligence Network agents.

    Every specialized agent registers executable domain tools and implements
    both an autonomous tool-execution plan and domain synthesis, while also
    automatically benefiting from LLM-driven ReAct tool calling whenever an
    LLM provider is configured.
    """

    def __init__(
        self,
        name: str,
        description: str,
        config: Optional[Dict[str, Any]] = None,
        data_manager: Optional[Any] = None,
        llm_client: Optional[LLMClient] = None,
        seed: Optional[str] = None,
    ):
        """
        Initialize the base agent.

        Args:
            name: Unique agent identifier (e.g., 'blockchain_analyst')
            description: Concise description of the agent's domain and mission
            config: Optional agent-specific configuration dictionary
            data_manager: Shared DataIntegrationManager instance (created lazily if omitted)
            llm_client: Shared LLMClient instance (created lazily if omitted)
            seed: Optional deterministic identifier seed
        """
        # Handle legacy callers that accidentally passed a config dict as 3rd positional arg
        if isinstance(seed, dict) and config is None:
            config = seed
            seed = None

        self.name = name
        self.description = description
        self.config = config or {}
        self.agent_id = seed or f"fin://{name}/{uuid.uuid4().hex[:8]}"
        self.logger = logging.getLogger(f"fin.agents.{name}")
        self.max_react_steps = int(self.config.get("max_react_steps", 4))

        self.data_manager = data_manager
        self.llm_client = llm_client or LLMClient(self.config.get("llm", {}))
        self._tools: Dict[str, AgentTool] = {}

        # Subclass-specific setup & tool registration
        self._initialize_agent()

    def _initialize_agent(self) -> None:
        """Hook for subclasses to initialize domain state and register tools."""
        self.logger.info("Initializing agent: %s (%s)", self.name, self.agent_id)

    def register_tool(
        self,
        name: str,
        description: str,
        parameters: Dict[str, Any],
        func: Any,
        tags: Optional[List[str]] = None,
    ) -> AgentTool:
        """Register an executable tool for this agent."""
        tool = make_tool(
            name=name,
            description=description,
            parameters=parameters,
            func=func,
            tags=tags,
        )
        self._tools[name] = tool
        return tool

    def get_tools(self) -> List[Dict[str, Any]]:
        """Return OpenAI-compatible schemas for all registered tools."""
        return [tool.to_openai_schema() for tool in self._tools.values()]

    async def call_tool(self, tool_name: str, **kwargs: Any) -> ToolCallRecord:
        """Invoke a registered tool by name and return its execution record."""
        tool = self._tools.get(tool_name)
        if tool is None:
            return ToolCallRecord(
                tool_name=tool_name,
                arguments=kwargs,
                result={"error": f"Unknown tool: {tool_name}"},
                success=False,
                error=f"Unknown tool: {tool_name}",
            )
        return await tool.execute(**kwargs)

    def _system_prompt(self) -> str:
        """Build the system prompt used during LLM-powered ReAct reasoning."""
        capabilities = "\n".join(f"- {cap}" for cap in self.get_capabilities())
        return (
            f"You are the {self.name} agent inside the FinChain Intelligence Network (FIN).\n"
            f"Role: {self.description}\n\n"
            f"Capabilities:\n{capabilities}\n\n"
            "Instructions:\n"
            "1. Use your available tools to gather real, verifiable data before answering.\n"
            "2. You may call multiple tools in sequence or in parallel.\n"
            "3. Ground every insight and recommendation in tool outputs and domain expertise.\n"
            "4. When you have enough evidence, respond ONLY with a valid JSON object matching:\n"
            "{\n"
            '  "insights": ["concise, data-backed insight 1", "..."],\n'
            '  "recommendations": ["actionable recommendation 1", "..."],\n'
            '  "confidence": 0.0 to 1.0,\n'
            '  "summary": "2-sentence domain summary"\n'
            "}\n"
        )

    async def _run_llm_react_loop(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Execute a multi-step LLM ReAct tool-calling loop."""
        if not self.llm_client.is_available:
            return None

        tool_schemas = self.get_tools()
        context_snippet = ""
        if context:
            safe_ctx = {
                k: v
                for k, v in context.items()
                if k in ("risk_profile", "entities", "subtask", "prior_findings") and v
            }
            if safe_ctx:
                context_snippet = f"\nAdditional Context:\n{json.dumps(safe_ctx, default=str)}"

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self._system_prompt()},
            {"role": "user", "content": f"Query: {query}{context_snippet}"},
        ]
        tool_records: List[ToolCallRecord] = []
        reasoning_steps: List[str] = [
            f"Started LLM ReAct loop using {self.llm_client.provider}/{self.llm_client.model}"
        ]

        try:
            for step in range(self.max_react_steps):
                is_last_step = step == self.max_react_steps - 1
                msg = await self.llm_client.chat_with_tools(
                    messages=messages,
                    tools=None if is_last_step else (tool_schemas or None),
                    json_mode=is_last_step,
                )

                tool_calls = getattr(msg, "tool_calls", None) or []
                if tool_calls and not is_last_step:
                    messages.append(
                        {
                            "role": "assistant",
                            "content": msg.content or "",
                            "tool_calls": [
                                {
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.function.name,
                                        "arguments": tc.function.arguments,
                                    },
                                }
                                for tc in tool_calls
                            ],
                        }
                    )

                    # Execute all requested tool calls concurrently
                    coros = []
                    call_meta = []
                    for tc in tool_calls:
                        try:
                            args = json.loads(tc.function.arguments or "{}")
                        except json.JSONDecodeError:
                            args = {}
                        reasoning_steps.append(
                            f"Step {step + 1}: Calling tool `{tc.function.name}` with {args}"
                        )
                        coros.append(self.call_tool(tc.function.name, **args))
                        call_meta.append(tc)

                    records = await asyncio.gather(*coros)
                    for tc, rec in zip(call_meta, records):
                        tool_records.append(rec)
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "content": json.dumps(rec.result, default=str)[:6000],
                            }
                        )
                    continue

                # Final answer produced
                raw_content = (msg.content or "").strip()
                parsed = self._parse_llm_json(raw_content)
                if parsed is not None:
                    reasoning_steps.append(
                        f"Step {step + 1}: Synthesized final grounded response from {len(tool_records)} tool call(s)"
                    )
                    parsed["mode"] = "llm_agentic"
                    parsed["tool_calls"] = [r.to_dict() for r in tool_records]
                    parsed["reasoning_steps"] = reasoning_steps
                    self._merge_tool_artifacts(parsed, tool_records)
                    return parsed
                break
        except Exception as exc:
            self.logger.warning(
                "LLM ReAct loop failed for %s (%s); falling back to autonomous tool mode.",
                self.name,
                exc,
            )

        return None

    @staticmethod
    def _parse_llm_json(raw_text: str) -> Optional[Dict[str, Any]]:
        """Extract a JSON object from an LLM response."""
        if not raw_text:
            return None
        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
        try:
            data = json.loads(cleaned)
            if isinstance(data, dict):
                return {
                    "insights": [str(x) for x in data.get("insights", [])],
                    "recommendations": [str(x) for x in data.get("recommendations", [])],
                    "confidence": float(min(1.0, max(0.0, data.get("confidence", 0.75)))),
                    "summary": str(data.get("summary", "")),
                }
        except Exception:
            pass
        return None

    def _merge_tool_artifacts(
        self, response: Dict[str, Any], tool_records: List[ToolCallRecord]
    ) -> None:
        """Promote structured domain artifacts from tool results into top-level response fields."""
        for rec in tool_records:
            if not rec.success or not isinstance(rec.result, dict):
                continue
            for key in ("portfolio_allocation", "portfolio_metrics", "alerts", "risks", "models", "trends"):
                if key in rec.result and rec.result[key] and key not in response:
                    response[key] = rec.result[key]

    async def aprocess_query(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Process a query asynchronously using the agentic pipeline:
        1. Attempt LLM-driven ReAct tool-calling loop if an LLM provider is configured.
        2. Otherwise run the agent's autonomous live-tool planning & synthesis pipeline.
        """
        if self.llm_client.is_available and self._tools:
            llm_result = await self._run_llm_react_loop(query, context)
            if llm_result is not None:
                return llm_result

        return await self._autonomous_execute(query, context or {})

    async def _autonomous_execute(
        self, query: str, context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Default autonomous execution wrapper for subclasses that override
        `_autonomous_execute` or only implement synchronous `process_query`.
        """
        result = await asyncio.to_thread(self._fallback_sync_query, query)
        result.setdefault("mode", "tool_autonomous")
        result.setdefault("tool_calls", [])
        result.setdefault("reasoning_steps", [])
        return result

    def _fallback_sync_query(self, query: str) -> Dict[str, Any]:
        """Hook for simple custom subclasses implementing only `process_query`."""
        return {
            "insights": [f"{self.name} processed query: {query}"],
            "recommendations": [],
            "confidence": 0.5,
        }

    def process_query(self, query: str) -> Dict[str, Any]:
        """
        Synchronous entry point for processing a user query.
        Safe to call from both synchronous code and inside an active asyncio event loop.
        """
        try:
            asyncio.get_running_loop()
            # Already inside an event loop: run coroutine in a dedicated worker thread
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(asyncio.run, self.aprocess_query(query)).result()
        except RuntimeError:
            return asyncio.run(self.aprocess_query(query))

    @abstractmethod
    def get_capabilities(self) -> List[str]:
        """Return a list of human-readable capability descriptions."""
        raise NotImplementedError

    def health_check(self) -> Dict[str, Any]:
        """Verify agent health, registered tools, and LLM provider status."""
        return {
            "status": "healthy",
            "name": self.name,
            "agent_id": self.agent_id,
            "version": self.__class__.__module__,
            "tools_registered": list(self._tools.keys()),
            "mode": "llm_agentic" if self.llm_client.is_available else "tool_autonomous",
            "llm": self.llm_client.provider_info(),
        }

    def __str__(self) -> str:
        return f"{self.name}: {self.description}"
