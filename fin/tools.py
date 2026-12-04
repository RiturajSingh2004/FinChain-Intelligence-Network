"""
FinChain Intelligence Network (FIN) - Agentic Tooling Layer

Provides a clean, schema-driven Tool abstraction for autonomous agents,
supporting both LLM function-calling (OpenAI-compatible tool schemas) and
deterministic autonomous tool execution with full observability traces.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger("fin.tools")


@dataclass
class ToolCallRecord:
    """Structured record of a single tool invocation for observability."""

    tool_name: str
    arguments: Dict[str, Any]
    result: Any = None
    success: bool = True
    error: Optional[str] = None
    duration_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "arguments": self.arguments,
            "result": self.result,
            "success": self.success,
            "error": self.error,
            "duration_ms": round(self.duration_ms, 2),
        }


@dataclass
class AgentTool:
    """An executable tool exposed to an autonomous agent."""

    name: str
    description: str
    parameters: Dict[str, Any]
    func: Callable[..., Any]
    tags: list[str] = field(default_factory=list)

    def to_openai_schema(self) -> Dict[str, Any]:
        """Convert this tool to OpenAI / Gemini / Groq function-calling schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    async def execute(self, **kwargs: Any) -> ToolCallRecord:
        """Execute the tool asynchronously and capture timing and errors."""
        start = time.perf_counter()
        try:
            # Filter kwargs to accepted parameters if function doesn't take **kwargs
            sig = inspect.signature(self.func)
            accepts_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            if accepts_var_kw:
                filtered_kwargs = kwargs
            else:
                filtered_kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}

            if inspect.iscoroutinefunction(self.func):
                result = await self.func(**filtered_kwargs)
            else:
                result = await asyncio.to_thread(self.func, **filtered_kwargs)

            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return ToolCallRecord(
                tool_name=self.name,
                arguments=filtered_kwargs,
                result=result,
                success=True,
                duration_ms=elapsed_ms,
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            logger.warning("Tool '%s' execution failed: %s", self.name, exc)
            return ToolCallRecord(
                tool_name=self.name,
                arguments=kwargs,
                result={"error": str(exc)},
                success=False,
                error=str(exc),
                duration_ms=elapsed_ms,
            )


def make_tool(
    name: str,
    description: str,
    parameters: Dict[str, Any],
    func: Callable[..., Any],
    tags: Optional[list[str]] = None,
) -> AgentTool:
    """Convenience constructor for AgentTool."""
    return AgentTool(
        name=name,
        description=description,
        parameters=parameters,
        func=func,
        tags=tags or [],
    )
