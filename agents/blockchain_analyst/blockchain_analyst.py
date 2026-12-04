"""
BlockchainAnalyst Agent - Autonomous on-chain analytics & smart contract risk agent.
"""

from __future__ import annotations

import asyncio
import re
from typing import Any, Dict, List, Optional

from fin.base_agent import BaseAgent
from fin.data_integration import DataIntegrationManager
from fin.llm import LLMClient

ETH_ADDRESS_RE = re.compile(r"\b0x[a-fA-F0-9]{40}\b")


class BlockchainAnalyst(BaseAgent):
    """
    Autonomous agent specializing in:
    1. Live blockchain network monitoring (Ethereum gas/blocks, Solana slot/epoch)
    2. On-chain address inspection & monitoring
    3. Smart contract bytecode risk heuristics & security evaluation
    4. Transaction anomaly screening
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        name: str = "blockchain_analyst",
        description: str = "Monitors live blockchain networks, inspects addresses, and analyzes smart contract risks",
        seed: Optional[str] = None,
        data_manager: Optional[DataIntegrationManager] = None,
        llm_client: Optional[LLMClient] = None,
    ):
        # Support legacy positional call BlockchainAnalyst("name", "desc")
        if isinstance(config, str):
            name = config
            config = None

        self.supported_networks: List[str] = []
        self.transaction_cache: Dict[str, Any] = {}
        self.monitored_addresses: Dict[str, Dict[str, Any]] = {}
        self.alert_thresholds: Dict[str, Any] = {}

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
        self.supported_networks = self.config.get(
            "supported_networks", ["ethereum", "solana", "avalanche", "polygon", "bitcoin"]
        )
        self.alert_thresholds = self.config.get(
            "alert_thresholds",
            {
                "large_transaction": 1000,
                "suspicious_pattern": 0.85,
                "contract_risk": 0.7,
            },
        )
        self._register_tools()

    def _register_tools(self) -> None:
        self.register_tool(
            name="get_network_status",
            description="Fetch live blockchain network telemetry (latest block height, gas price in gwei, congestion level, or Solana epoch/slot).",
            parameters={
                "type": "object",
                "properties": {
                    "network": {
                        "type": "string",
                        "description": "Blockchain network name (ethereum, solana, polygon, avalanche, bitcoin).",
                        "default": "ethereum",
                    }
                },
            },
            func=self.data_manager.blockchain_data.get_network_status,
            tags=["blockchain", "telemetry"],
        )
        self.register_tool(
            name="inspect_address",
            description="Inspect an on-chain Ethereum address to retrieve its ETH balance and determine whether it is an EOA or smart contract.",
            parameters={
                "type": "object",
                "properties": {
                    "address": {"type": "string", "description": "0x-prefixed blockchain address"},
                    "network": {"type": "string", "default": "ethereum"},
                },
                "required": ["address"],
            },
            func=self.data_manager.blockchain_data.inspect_address,
            tags=["blockchain", "address"],
        )
        self.register_tool(
            name="analyze_contract",
            description="Run on-chain bytecode inspection and security risk scoring for a smart contract address.",
            parameters={
                "type": "object",
                "properties": {
                    "contract_address": {"type": "string", "description": "Smart contract address"},
                    "network": {"type": "string", "default": "ethereum"},
                },
                "required": ["contract_address"],
            },
            func=self.analyze_contract,
            tags=["blockchain", "security"],
        )
        self.register_tool(
            name="monitor_address",
            description="Register a blockchain address for threshold and anomaly monitoring.",
            parameters={
                "type": "object",
                "properties": {
                    "address": {"type": "string", "description": "Wallet or contract address"},
                    "network": {"type": "string", "default": "ethereum"},
                },
                "required": ["address"],
            },
            func=self.monitor_address,
            tags=["blockchain", "monitoring"],
        )

    async def _autonomous_execute(self, query: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Plan and execute live blockchain tools based on query intent and entities."""
        query_lower = query.lower()
        insights: List[str] = []
        recommendations: List[str] = []
        alerts: List[str] = []
        reasoning_steps: List[str] = []
        tool_records = []

        # Detect target network(s)
        networks = [n for n in ("ethereum", "solana", "polygon", "avalanche", "bitcoin") if n in query_lower]
        if not networks:
            networks = ["ethereum"]

        # Detect any 0x addresses in query
        addresses = ETH_ADDRESS_RE.findall(query)

        # Build parallel tool plan
        tasks = []
        primary_net = networks[0]
        reasoning_steps.append(f"Selected primary network `{primary_net}` for live telemetry lookup.")
        tasks.append(self.call_tool("get_network_status", network=primary_net))

        if len(networks) > 1 and networks[1] in ("ethereum", "solana"):
            reasoning_steps.append(f"Fetching secondary network telemetry for `{networks[1]}`.")
            tasks.append(self.call_tool("get_network_status", network=networks[1]))

        for addr in addresses[:2]:
            reasoning_steps.append(f"Detected on-chain address `{addr}`; inspecting balance and contract risk.")
            tasks.append(self.call_tool("inspect_address", address=addr, network="ethereum"))
            tasks.append(self.call_tool("analyze_contract", contract_address=addr, network="ethereum"))

        records = await asyncio.gather(*tasks)
        tool_records.extend(records)

        # Synthesize live telemetry
        for rec in records:
            if not rec.success or not isinstance(rec.result, dict):
                continue
            res = rec.result
            if rec.tool_name == "get_network_status":
                net = res.get("network", primary_net).title()
                if res.get("network") == "ethereum":
                    blk = res.get("latest_block")
                    gas = res.get("gas_price_gwei")
                    cong = res.get("congestion", "moderate")
                    src = "live RPC" if res.get("source") == "live_rpc" else "fallback estimate"
                    blk_txt = f"block #{blk:,}" if blk else "latest block"
                    insights.append(
                        f"Ethereum ({src}) is at {blk_txt} with gas at {gas} gwei ({cong} congestion)."
                    )
                    if isinstance(gas, (int, float)) and gas > 40:
                        alerts.append(f"Elevated Ethereum gas ({gas} gwei); execution costs are high.")
                        recommendations.append("Defer non-urgent transactions or route via Layer 2 rollups (Arbitrum/Base/Optimism).")
                    else:
                        recommendations.append("Current Ethereum gas conditions are favorable for on-chain execution and batching.")
                elif res.get("network") == "solana" and res.get("absolute_slot"):
                    insights.append(
                        f"Solana live RPC is at slot {res['absolute_slot']:,} (epoch {res.get('epoch')}, block height {res.get('block_height'):,})."
                    )
                    recommendations.append("Use priority fees dynamically on Solana during peak DEX/NFT congestion windows.")

            elif rec.tool_name == "inspect_address" and res.get("source") == "live_rpc":
                insights.append(
                    f"Address {res['address']} is a {res['account_type'].replace('_', ' ')} holding {res['balance_eth']} ETH (bytecode: {res['bytecode_size_bytes']} bytes)."
                )

            elif rec.tool_name == "analyze_contract":
                score = res.get("risk_score", 0.0)
                insights.append(
                    f"Smart contract {res.get('contract_address')} scored {score:.2f}/1.00 risk ({res.get('vulnerability_count', 0)} flagged bytecode patterns)."
                )
                for w in res.get("warnings", []):
                    alerts.append(w)
                for r in res.get("recommendations", []):
                    recommendations.append(r)

        # Smart contract security query without explicit address
        if any(term in query_lower for term in ("smart contract", "contract", "audit", "vulnerability", "security", "defi")):
            if not addresses:
                reasoning_steps.append("Applied smart contract security risk framework (no specific 0x address supplied).")
                insights.append(
                    "Key smart contract risk vectors in DeFi include reentrancy, flash-loan oracle manipulation, unguarded proxy upgrades, and unchecked external calls."
                )
                alerts.append("Unverified or non-timelocked upgradeable proxy contracts carry elevated governance takeover risk.")
                recommendations.append("Require multi-firm formal audits, verified block-explorer source code, and >=48h timelocks on admin keys.")
                recommendations.append("Provide a specific 0x contract address to run live on-chain bytecode and opcode inspection.")

        # Anomaly / transaction monitoring query
        if any(term in query_lower for term in ("anomaly", "suspicious", "fraud", "whale", "transaction", "wallet")):
            reasoning_steps.append("Evaluated transaction anomaly & whale monitoring thresholds.")
            insights.append(
                f"Active anomaly thresholds: large-transfer alert >={self.alert_thresholds.get('large_transaction', 1000)} native units, contract risk >={self.alert_thresholds.get('contract_risk', 0.7)}."
            )
            recommendations.append("Enable real-time mempool and whale-wallet clustering alerts for outflows exceeding treasury thresholds.")

        confidence = min(0.92, 0.45 + 0.12 * len(insights) + 0.08 * len(tool_records))
        return {
            "insights": insights,
            "recommendations": list(dict.fromkeys(recommendations)),
            "alerts": list(dict.fromkeys(alerts)),
            "confidence": round(confidence, 2),
            "mode": "tool_autonomous",
            "tool_calls": [r.to_dict() for r in tool_records],
            "reasoning_steps": reasoning_steps,
        }

    def get_capabilities(self) -> List[str]:
        return [
            "Fetch live blockchain network telemetry (Ethereum gas/blocks, Solana slot/epoch)",
            "Inspect on-chain addresses for balance and EOA vs smart contract classification",
            "Analyze smart contract bytecode for upgradeable proxy and security risk patterns",
            "Configure real-time address monitoring and anomaly thresholds",
            "Evaluate DeFi protocol smart contract security posture",
        ]

    def monitor_address(self, address: str, network: str = "ethereum") -> Dict[str, Any]:
        """Register an address for monitoring and inspect its live state."""
        net = network.lower()
        if net not in self.supported_networks:
            return {"error": f"Unsupported network: {network}"}

        inspection = self.data_manager.blockchain_data.inspect_address(address, net)
        record = {
            "status": "monitoring",
            "address": address,
            "network": net,
            "alerts_configured": ["large_transactions", "suspicious_patterns", "contract_interactions"],
            "thresholds": self.alert_thresholds,
            "snapshot": inspection,
        }
        self.monitored_addresses[f"{net}:{address}"] = record
        return record

    def analyze_contract(self, contract_address: str, network: str = "ethereum") -> Dict[str, Any]:
        """Analyze a smart contract for bytecode patterns and security risks."""
        net = network.lower()
        if net not in self.supported_networks:
            return {"error": f"Unsupported network: {network}"}
        return self.data_manager.blockchain_data.analyze_smart_contract(net, contract_address)
