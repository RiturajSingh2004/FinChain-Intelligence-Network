"""
CryptoEconomics Agent - Autonomous tokenomics & live DeFi protocol economics agent.
"""

from __future__ import annotations

import asyncio
import math
from typing import Any, Dict, List, Optional

from fin.base_agent import BaseAgent
from fin.data_integration import DataIntegrationManager
from fin.llm import LLMClient

COIN_ALIASES = {
    "btc": "bitcoin",
    "bitcoin": "bitcoin",
    "eth": "ethereum",
    "ethereum": "ethereum",
    "sol": "solana",
    "solana": "solana",
    "avax": "avalanche-2",
    "avalanche": "avalanche-2",
    "link": "chainlink",
    "chainlink": "chainlink",
    "uni": "uniswap",
    "aave": "aave",
    "arb": "arbitrum",
}

PROTOCOL_SLUGS = ["uniswap", "aave", "lido", "curve", "compound", "makerdao", "eigenlayer", "balancer"]


class CryptoEconomics(BaseAgent):
    """
    Autonomous agent specializing in:
    1. Live DeFi protocol TVL & chain distribution analytics (via DeFiLlama)
    2. Live crypto market cap, price, and volume tracking (via CoinGecko)
    3. Quantitative tokenomics sustainability, inflation/burn & FDV modeling
    4. Risk-adjusted DeFi yield strategy evaluation
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        name: str = "crypto_economics",
        description: str = "Models tokenomics and analyzes live DeFi protocols, TVL, and crypto market economics",
        seed: Optional[str] = None,
        data_manager: Optional[DataIntegrationManager] = None,
        llm_client: Optional[LLMClient] = None,
    ):
        if isinstance(config, str):
            name = config
            config = None

        self.token_models: Dict[str, Any] = {}
        self.defi_protocols: Dict[str, Dict[str, Any]] = {}
        self.economic_indicators: Dict[str, Any] = {}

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
        self.defi_protocols = {
            "uniswap": {"tvl": 5_400_000_000, "sustainable_score": 0.86, "category": "Dexes"},
            "aave": {"tvl": 12_500_000_000, "sustainable_score": 0.85, "category": "Lending"},
            "curve": {"tvl": 2_100_000_000, "sustainable_score": 0.78, "category": "Dexes"},
            "compound": {"tvl": 2_300_000_000, "sustainable_score": 0.80, "category": "Lending"},
            "lido": {"tvl": 24_000_000_000, "sustainable_score": 0.84, "category": "Liquid Staking"},
        }
        self._register_tools()

    def _register_tools(self) -> None:
        self.register_tool(
            name="get_defi_protocol_metrics",
            description="Fetch live TVL, category, and top chain breakdown for a DeFi protocol from DeFiLlama.",
            parameters={
                "type": "object",
                "properties": {
                    "protocol": {"type": "string", "description": "Protocol slug (e.g., aave, uniswap, lido, curve)"}
                },
                "required": ["protocol"],
            },
            func=self.data_manager.defi_data.get_protocol_metrics,
            tags=["defi", "tvl"],
        )
        self.register_tool(
            name="get_top_defi_protocols",
            description="Fetch the top DeFi protocols globally ranked by live Total Value Locked (TVL).",
            parameters={
                "type": "object",
                "properties": {"limit": {"type": "integer", "default": 6}},
            },
            func=self.data_manager.defi_data.get_top_protocols,
            tags=["defi", "tvl"],
        )
        self.register_tool(
            name="get_crypto_price",
            description="Fetch live USD price, market cap, 24h volume, and 24h price change for a cryptocurrency via CoinGecko.",
            parameters={
                "type": "object",
                "properties": {
                    "coin_id": {"type": "string", "description": "CoinGecko coin ID (e.g., bitcoin, ethereum, solana)"}
                },
                "required": ["coin_id"],
            },
            func=self.data_manager.financial_data.get_crypto_price,
            tags=["crypto", "market"],
        )
        self.register_tool(
            name="evaluate_token_model",
            description="Quantitatively evaluate a tokenomic model (inflation, burn rate, sustainability score, time to max supply).",
            parameters={
                "type": "object",
                "properties": {
                    "max_supply": {"type": "number"},
                    "initial_supply": {"type": "number"},
                    "emission_rate": {"type": "number"},
                    "utility_score": {"type": "number"},
                    "burn_rate": {"type": "number"},
                },
            },
            func=self._evaluate_token_model_tool,
            tags=["tokenomics"],
        )
        self.register_tool(
            name="analyze_defi_opportunity",
            description="Assess risk-adjusted yield, impermanent loss, and sustainability for a DeFi strategy (liquidity, lending, farming, staking).",
            parameters={
                "type": "object",
                "properties": {
                    "protocol": {"type": "string"},
                    "strategy": {"type": "string", "enum": ["liquidity", "lending", "farming", "staking"]},
                },
                "required": ["protocol", "strategy"],
            },
            func=self.analyze_defi_opportunity,
            tags=["defi", "yield"],
        )

    def _evaluate_token_model_tool(
        self,
        max_supply: float = 1_000_000_000,
        initial_supply: float = 250_000_000,
        emission_rate: float = 25_000_000,
        utility_score: float = 0.65,
        burn_rate: float = 0.02,
    ) -> Dict[str, Any]:
        return self.evaluate_token_model(
            {
                "max_supply": max_supply,
                "initial_supply": initial_supply,
                "emission_rate": emission_rate,
                "utility_score": utility_score,
                "burn_rate": burn_rate,
            }
        )

    async def _autonomous_execute(self, query: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Plan and execute live DeFi/crypto-economics tools based on query."""
        query_lower = query.lower()
        insights: List[str] = []
        recommendations: List[str] = []
        models: List[Dict[str, Any]] = []
        reasoning_steps: List[str] = []
        defi_tvl_chart_data: Dict[str, float] = {}

        # Identify mentioned protocols & coins
        mentioned_protocols = [p for p in PROTOCOL_SLUGS if p in query_lower]
        mentioned_coins = list(
            dict.fromkeys(cid for alias, cid in COIN_ALIASES.items() if alias in query_lower.split() or alias in query_lower)
        )

        tasks = []
        if mentioned_protocols:
            for proto in mentioned_protocols[:3]:
                reasoning_steps.append(f"Fetching live DeFiLlama metrics for `{proto}`.")
                tasks.append(self.call_tool("get_defi_protocol_metrics", protocol=proto))
        else:
            reasoning_steps.append("Fetching top global DeFi protocols by live TVL from DeFiLlama.")
            tasks.append(self.call_tool("get_top_defi_protocols", limit=6))

        for coin in (mentioned_coins[:2] if mentioned_coins else ["ethereum"]):
            reasoning_steps.append(f"Fetching live CoinGecko market metrics for `{coin}`.")
            tasks.append(self.call_tool("get_crypto_price", coin_id=coin))

        if any(t in query_lower for t in ("tokenomics", "token", "inflation", "supply", "emission", "valuation")):
            reasoning_steps.append("Running quantitative tokenomics sustainability model.")
            tasks.append(self.call_tool("evaluate_token_model"))

        records = await asyncio.gather(*tasks)

        for rec in records:
            if not rec.success:
                continue
            res = rec.result
            if rec.tool_name == "get_defi_protocol_metrics" and isinstance(res, dict) and not res.get("error"):
                tvl_b = res["tvl_usd"] / 1e9
                defi_tvl_chart_data[res["protocol"]] = round(tvl_b, 2)
                chains = ", ".join(res.get("chains", [])[:4]) or "Multi-chain"
                src = "live" if res.get("source") == "defillama_live" else "cached"
                insights.append(
                    f"{res['protocol']} ({res.get('category', 'DeFi')}, {src}) holds ${tvl_b:.2f}B TVL across {chains}."
                )
                recommendations.append(
                    f"Evaluate {res['protocol']}'s organic protocol fee capture relative to token emissions before committing liquidity."
                )

            elif rec.tool_name == "get_top_defi_protocols" and isinstance(res, list) and res:
                top_names = []
                for p in res[:5]:
                    tvl_b = p["tvl_usd"] / 1e9
                    defi_tvl_chart_data[p["name"]] = round(tvl_b, 2)
                    top_names.append(f"{p['name']} (${tvl_b:.2f}B)")
                insights.append(f"Top DeFi protocols by TVL: {', '.join(top_names)}.")
                recommendations.append(
                    "Prioritize real-yield protocols with durable TVL and fee-sharing over high-inflation liquidity mining."
                )

            elif rec.tool_name == "get_crypto_price" and isinstance(res, dict) and res.get("price_usd"):
                mcap_b = (res.get("market_cap_usd") or 0) / 1e9
                chg = res.get("price_change_24h_percent", 0.0)
                insights.append(
                    f"{res['id'].title()} live price: ${res['price_usd']:,.2f} (24h: {chg:+.2f}%, Market Cap: ${mcap_b:.1f}B)."
                )

            elif rec.tool_name == "evaluate_token_model" and isinstance(res, dict):
                insights.append(
                    f"Baseline tokenomics model: sustainability score {res['sustainability_score']:.2f}/1.00, annual inflation {res['annual_inflation']}, deflationary={res['is_deflationary']}."
                )
                models.append({"type": "tokenomics_sustainability", **res})
                recommendations.extend(res.get("recommendations", []))

        if any(t in query_lower for t in ("yield", "farming", "staking", "liquidity", "lending")):
            target_proto = mentioned_protocols[0] if mentioned_protocols else "aave"
            strategy = "lending" if "lend" in query_lower else "farming" if "farm" in query_lower else "liquidity"
            opp = self.analyze_defi_opportunity(target_proto, strategy)
            if not opp.get("error"):
                insights.append(
                    f"DeFi {strategy} assessment on {opp['protocol'].title()}: est. APY {opp['estimated_annual_yield']}, risk score {opp['risk_score']:.2f}, sustainability {opp['sustainability_score']:.2f}."
                )
                recommendations.extend(opp.get("recommendations", []))

        confidence = min(0.92, 0.45 + 0.12 * len(insights) + 0.08 * len(records))
        return {
            "insights": insights,
            "recommendations": list(dict.fromkeys(recommendations)),
            "models": models,
            "defi_tvl_data": defi_tvl_chart_data,
            "confidence": round(confidence, 2),
            "mode": "tool_autonomous",
            "tool_calls": [r.to_dict() for r in records],
            "reasoning_steps": reasoning_steps,
        }

    def get_capabilities(self) -> List[str]:
        return [
            "Fetch live DeFi protocol TVL and chain breakdowns via DeFiLlama",
            "Track live cryptocurrency prices, market caps, and 24h momentum via CoinGecko",
            "Model tokenomics sustainability, inflation schedules, and burn mechanics",
            "Evaluate risk-adjusted DeFi yield farming, lending, and liquidity strategies",
        ]

    def evaluate_token_model(self, token_details: Dict[str, Any]) -> Dict[str, Any]:
        """Quantitatively evaluate a token economic model."""
        max_supply = token_details.get("max_supply", math.inf)
        initial_supply = token_details.get("initial_supply", 0)
        emission_rate = token_details.get("emission_rate", 0)
        utility_score = float(token_details.get("utility_score", 0))
        burn_rate = float(token_details.get("burn_rate", 0))

        inflation_rate = emission_rate / initial_supply if initial_supply > 0 else 0.0
        net_inflation = inflation_rate - burn_rate
        deflationary = net_inflation < 0

        sustainability_score = 0.30
        if max_supply < math.inf:
            sustainability_score += 0.20
        if utility_score > 0:
            sustainability_score += min(1.0, utility_score) * 0.30
        if deflationary:
            sustainability_score += 0.20
        elif inflation_rate < 0.05:
            sustainability_score += 0.10

        sustainability_score = round(min(1.0, sustainability_score), 2)
        if max_supply == math.inf:
            time_to_max = "infinity"
        elif emission_rate > 0:
            time_to_max = f"{max(0.0, (max_supply - initial_supply) / emission_rate):.1f} years"
        else:
            time_to_max = "no emission"

        return {
            "sustainability_score": sustainability_score,
            "is_deflationary": deflationary,
            "annual_inflation": f"{inflation_rate:.2%}",
            "net_inflation": f"{net_inflation:.2%}",
            "time_to_max_supply": time_to_max,
            "recommendations": [
                "Increase token utility beyond governance to drive organic demand"
                if utility_score < 0.5
                else "Token exhibits solid utility-driven demand mechanics",
                "Consider fee-burn or buyback mechanisms to offset emissions"
                if not deflationary
                else "Deflationary net supply supports long-term value accrual",
                "Reduce emission rate to curb unlock dilution pressure"
                if inflation_rate > 0.15
                else "Emission schedule is within sustainable bounds",
            ],
        }

    def analyze_defi_opportunity(self, protocol: str, strategy: str) -> Dict[str, Any]:
        """Evaluate a specific DeFi protocol strategy."""
        proto_key = protocol.lower()
        protocol_data = self.defi_protocols.get(proto_key)
        if not protocol_data:
            live = self.data_manager.defi_data.get_protocol_metrics(proto_key)
            if live.get("tvl_usd"):
                protocol_data = {"tvl": live["tvl_usd"], "sustainable_score": 0.72}
            else:
                return {
                    "error": f"Protocol {protocol} not found in database",
                    "recommendations": ["Focus on established audited protocols with substantial TVL"],
                }

        strategy_map = {
            "liquidity": (0.10, 0.035, "Impermanent loss from asset price divergence"),
            "lending": (-0.10, -0.01, "Borrower bad debt and utilization rate spikes"),
            "farming": (0.20, 0.09, "Reward token price decay and high emission dilution"),
            "staking": (-0.15, -0.005, "Validator slashing and unbonding lockup risk"),
        }
        risk_adj, yield_adj, strategy_risk = strategy_map.get(
            strategy.lower(), (0.0, 0.0, "General smart contract and market volatility risk")
        )
        risk_score = round(max(0.1, min(0.9, 0.5 + risk_adj)), 2)
        estimated_yield = round(max(0.01, 0.05 + yield_adj), 4)
        sustainability = float(protocol_data.get("sustainable_score", 0.7))

        return {
            "protocol": protocol,
            "strategy": strategy,
            "estimated_annual_yield": f"{estimated_yield:.2%}",
            "risk_score": risk_score,
            "risk_factors": [strategy_risk, "Smart contract vulnerabilities", "Regulatory uncertainty"],
            "sustainability_score": sustainability,
            "recommendations": [
                f"Consider {'increasing' if risk_score < 0.4 else 'sizing conservatively'} allocation based on risk tolerance",
                f"Protocol sustainability is {'strong' if sustainability > 0.75 else 'moderate'} ({sustainability:.2f}/1.00)",
                f"Expected yield {'adequately compensates' if estimated_yield / risk_score >= 0.1 else 'may not fully compensate'} for strategy risk",
            ],
        }
