"""
FinChain Intelligence Network (FIN) - Universal LLM Client

Supports any OpenAI-compatible chat/tool-calling provider:
- OpenAI (OPENAI_API_KEY)
- Google Gemini OpenAI-compatible endpoint (GEMINI_API_KEY)
- Groq (GROQ_API_KEY)
- Custom / Local Ollama / OpenRouter (LLM_API_KEY + LLM_BASE_URL + LLM_MODEL)

Gracefully disables LLM calls when no provider credentials are configured,
allowing the network to run seamlessly in autonomous tool-execution mode.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("fin.llm")


class LLMClient:
    """Async OpenAI-compatible LLM client with automatic provider discovery."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.provider: str = "none"
        self.api_key: Optional[str] = None
        self.base_url: Optional[str] = None
        self.model: str = self.config.get("model") or os.environ.get("LLM_MODEL", "")
        self.temperature: float = float(self.config.get("temperature", 0.2))
        self.timeout: float = float(self.config.get("timeout", 45.0))
        self._client: Any = None

        if self.config.get("disable_llm", False):
            return

        self._resolve_provider()

    def _resolve_provider(self) -> None:
        """Detect available LLM credentials from config or environment."""
        explicit_key = self.config.get("api_key") or os.environ.get("LLM_API_KEY")
        explicit_url = self.config.get("base_url") or os.environ.get("LLM_BASE_URL")

        if explicit_key or explicit_url:
            self.api_key = explicit_key or "ollama"
            self.base_url = explicit_url
            self.provider = "custom"
            self.model = self.model or "gpt-4o-mini"
        elif os.environ.get("OPENAI_API_KEY"):
            self.api_key = os.environ["OPENAI_API_KEY"]
            self.provider = "openai"
            self.model = self.model or "gpt-4o-mini"
        elif os.environ.get("GEMINI_API_KEY"):
            self.api_key = os.environ["GEMINI_API_KEY"]
            self.base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
            self.provider = "gemini"
            self.model = self.model or "gemini-2.0-flash"
        elif os.environ.get("GROQ_API_KEY"):
            self.api_key = os.environ["GROQ_API_KEY"]
            self.base_url = "https://api.groq.com/openai/v1"
            self.provider = "groq"
            self.model = self.model or "llama-3.3-70b-versatile"

        if self.api_key:
            try:
                from openai import AsyncOpenAI

                client_kwargs: Dict[str, Any] = {
                    "api_key": self.api_key,
                    "timeout": self.timeout,
                }
                if self.base_url:
                    client_kwargs["base_url"] = self.base_url
                self._client = AsyncOpenAI(**client_kwargs)
                logger.info(
                    "LLMClient initialized (provider=%s, model=%s)", self.provider, self.model
                )
            except Exception as exc:
                logger.warning("Failed to initialize AsyncOpenAI client: %s", exc)
                self._client = None
                self.provider = "none"

    @property
    def is_available(self) -> bool:
        """Whether an active LLM provider is configured and ready."""
        return self._client is not None

    def provider_info(self) -> Dict[str, Any]:
        """Return non-sensitive metadata about the configured LLM provider."""
        return {
            "available": self.is_available,
            "provider": self.provider,
            "model": self.model if self.is_available else None,
            "base_url": self.base_url if self.is_available else None,
        }

    async def chat_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: Optional[float] = None,
        json_mode: bool = False,
    ) -> Any:
        """Send a chat completion request with optional function-calling tools."""
        if not self._client:
            raise RuntimeError("No LLM provider configured.")

        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if json_mode and not tools:
            kwargs["response_format"] = {"type": "json_object"}

        response = await self._client.chat.completions.create(**kwargs)
        return response.choices[0].message
