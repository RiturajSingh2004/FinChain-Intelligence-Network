#!/usr/bin/env python3
"""
FinChain Intelligence Network (FIN) - Configuration & Network Bootstrap
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from typing import Any, Dict, Optional

import yaml
from dotenv import load_dotenv

from agents.blockchain_analyst.blockchain_analyst import BlockchainAnalyst
from agents.crypto_economics.crypto_economics import CryptoEconomics
from agents.fintech_navigator.fintech_navigator import FinTechNavigator
from agents.ml_investment_strategist.ml_investment_strategist import MLInvestmentStrategist
from agents.regulatory_compliance.regulatory_compliance import RegulatoryCompliance
from fin.data_integration import DataIntegrationManager
from fin.llm import LLMClient
from fin.orchestrator import FinChainOrchestrator

load_dotenv()


def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None) -> None:
    """Configure application-wide logging."""
    numeric_level = getattr(logging, log_level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Invalid log level: {log_level}")

    log_kwargs: Dict[str, Any] = {
        "level": numeric_level,
        "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        "datefmt": "%Y-%m-%d %H:%M:%S",
    }
    if log_file:
        log_dir = os.path.dirname(os.path.abspath(log_file))
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        log_kwargs["filename"] = log_file
        log_kwargs["filemode"] = "a"

    logging.basicConfig(**log_kwargs)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from a JSON or YAML file."""
    logger = logging.getLogger("fin.config")
    if not config_path or not os.path.exists(config_path):
        logger.warning("Configuration file %s not found; using defaults.", config_path)
        return {}

    try:
        ext = os.path.splitext(config_path)[1].lower()
        with open(config_path, "r", encoding="utf-8") as fh:
            if ext == ".json":
                return json.load(fh) or {}
            if ext in (".yaml", ".yml"):
                return yaml.safe_load(fh) or {}
            logger.warning("Unsupported config format: %s", ext)
    except Exception as exc:
        logger.error("Error loading configuration file %s: %s", config_path, exc)
    return {}


def initialize_fin_network(config: Optional[Dict[str, Any]] = None) -> FinChainOrchestrator:
    """
    Initialize the FinChain Intelligence Network with a shared DataIntegrationManager,
    LLMClient, FinChainOrchestrator, and all configured specialized agents.
    """
    logger = logging.getLogger("fin.config")
    merged: Dict[str, Any] = {
        "enable_handoffs": True,
        "default_agents": ["all"],
        **(config or {}),
    }

    data_manager = DataIntegrationManager(merged.get("data_integration", {}))
    llm_client = LLMClient(merged.get("llm", {}))
    orchestrator = FinChainOrchestrator(config=merged, llm_client=llm_client)

    agents_to_register = merged.get("default_agents", ["all"])
    register_all = "all" in agents_to_register

    agent_registry = [
        ("blockchain_analyst", BlockchainAnalyst),
        ("crypto_economics", CryptoEconomics),
        ("fintech_navigator", FinTechNavigator),
        ("ml_investment_strategist", MLInvestmentStrategist),
        ("regulatory_compliance", RegulatoryCompliance),
    ]

    for key, cls in agent_registry:
        if register_all or key in agents_to_register:
            agent = cls(
                config=merged.get(key, {}),
                data_manager=data_manager,
                llm_client=llm_client,
            )
            orchestrator.register_agent(agent)

    logger.info(
        "Initialized FIN network with %d agents (mode=%s)",
        len(orchestrator.get_registered_agents()),
        "llm_agentic" if llm_client.is_available else "tool_autonomous",
    )
    return orchestrator


def save_default_config(output_path: str) -> None:
    """Write a default YAML or JSON configuration file."""
    default_config = {
        "enable_handoffs": True,
        "default_agents": ["all"],
        "llm": {"temperature": 0.2, "timeout": 45},
        "data_integration": {"cache_ttl": 300, "timeout": 6.0, "offline_mode": False},
        "logging": {"level": "INFO", "file": "logs/finchain.log"},
        "web_interface": {"host": "127.0.0.1", "port": 7860, "share": False},
        "blockchain_analyst": {
            "supported_networks": ["ethereum", "solana", "avalanche", "polygon", "bitcoin"]
        },
        "crypto_economics": {
            "defi_protocols_to_track": ["aave", "uniswap", "lido", "curve", "compound"]
        },
        "fintech_navigator": {"trending_threshold": 0.15},
        "ml_investment_strategist": {
            "risk_profiles": ["conservative", "moderate", "aggressive"]
        },
        "regulatory_compliance": {
            "jurisdictions_to_track": ["us", "eu", "uk", "sg", "in"]
        },
    }

    ext = os.path.splitext(output_path)[1].lower()
    parent = os.path.dirname(os.path.abspath(output_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        if ext == ".json":
            json.dump(default_config, fh, indent=2)
        else:
            yaml.safe_dump(default_config, fh, sort_keys=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="FinChain Intelligence Network Configuration")
    parser.add_argument("--config", type=str, help="Path to configuration file")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level")
    parser.add_argument("--log-file", type=str, help="Path to log file")
    parser.add_argument("--generate-config", type=str, help="Generate default config file at path")
    args = parser.parse_args()

    setup_logging(args.log_level, args.log_file)

    if args.generate_config:
        save_default_config(args.generate_config)
        print(f"Default configuration saved to {args.generate_config}")
        return

    cfg = load_config(args.config) if args.config else {}
    orchestrator = initialize_fin_network(cfg)
    print(json.dumps(orchestrator.health_check(), indent=2))


if __name__ == "__main__":
    main()
