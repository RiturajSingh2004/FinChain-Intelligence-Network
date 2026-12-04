"""
FinChain Intelligence Network (FIN) - Core Framework Package
"""

from .base_agent import BaseAgent, QueryRequest, QueryResponse
from .data_integration import DataIntegrationManager
from .llm import LLMClient
from .orchestrator import FinChainOrchestrator
from .tools import AgentTool, ToolCallRecord, make_tool
from .trust import EvidencePackExporter, ResearchHistoryStore, TrustLayer

__all__ = [
    "AgentTool",
    "BaseAgent",
    "DataIntegrationManager",
    "EvidencePackExporter",
    "FinChainOrchestrator",
    "LLMClient",
    "QueryRequest",
    "QueryResponse",
    "ResearchHistoryStore",
    "ToolCallRecord",
    "TrustLayer",
    "make_tool",
]
