"""
FinChain Intelligence Network (FIN) - Data Integration Module

Provides thread-safe caching, rate limiting, and live public API integrations
for blockchain RPCs (Ethereum/Solana), market data (CoinGecko), DeFi TVL & yields
(DeFiLlama), financial/crypto news (CryptoCompare / NewsAPI), and regulatory
knowledge bases, with graceful offline fallbacks.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from functools import wraps
from typing import Any, Callable, Dict, List, Optional

import requests


class APIError(Exception):
    """Exception raised for external API errors."""


class DataIntegrationManager:
    """
    Unified manager for external data integrations with TTL caching
    and thread-safe per-API rate limiting.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.logger = logging.getLogger("fin.data_integration")
        self.config = config or {}
        self.cache: Dict[str, tuple[float, Any]] = {}
        self.cache_ttl: int = int(self.config.get("cache_ttl", 300))
        self.timeout: float = float(self.config.get("timeout", 6.0))
        self.offline_mode: bool = bool(
            self.config.get("offline_mode", os.environ.get("FIN_OFFLINE_MODE", "").lower() == "true")
        )
        self.api_rate_limits: Dict[str, Dict[str, Any]] = {}
        self.api_last_called: Dict[str, float] = {}
        self._lock = threading.Lock()

        # Initialize domain integration modules
        self.blockchain_data = BlockchainDataIntegration(self, self.config.get("blockchain_data", {}))
        self.financial_data = FinancialDataIntegration(self, self.config.get("financial_data", {}))
        self.defi_data = DeFiDataIntegration(self, self.config.get("defi_data", {}))
        self.news_data = NewsDataIntegration(self, self.config.get("news_data", {}))
        self.regulatory_data = RegulatoryDataIntegration(self, self.config.get("regulatory_data", {}))

    def get_with_cache(
        self,
        key: str,
        fetch_function: Callable[..., Any],
        *args: Any,
        ttl: Optional[int] = None,
        **kwargs: Any,
    ) -> Any:
        """Retrieve data from cache if valid, otherwise fetch and cache."""
        now = time.time()
        effective_ttl = self.cache_ttl if ttl is None else ttl

        with self._lock:
            if key in self.cache:
                cached_time, cached_data = self.cache[key]
                if now - cached_time < effective_ttl:
                    return cached_data

        data = fetch_function(*args, **kwargs)
        with self._lock:
            self.cache[key] = (time.time(), data)
        return data

    def wait_for_rate_limit(self, api_name: str, max_calls: int, period: int) -> None:
        """Enforce a sliding-window rate limit for the given API."""
        sleep_time = 0.0
        with self._lock:
            now = time.time()
            limits = self.api_rate_limits.setdefault(
                api_name, {"max_calls": max_calls, "period": period, "calls": []}
            )
            limits["calls"] = [t for t in limits["calls"] if now - t < period]
            if len(limits["calls"]) >= max_calls:
                oldest = min(limits["calls"])
                sleep_time = max(0.0, period - (now - oldest))
            else:
                limits["calls"].append(now)
                self.api_last_called[api_name] = now

        if sleep_time > 0:
            self.logger.debug("Rate limit reached for %s; sleeping %.2fs", api_name, sleep_time)
            time.sleep(min(sleep_time, 5.0))
            with self._lock:
                self.api_rate_limits[api_name]["calls"].append(time.time())
                self.api_last_called[api_name] = time.time()

    def rate_limited(self, api_name: str, max_calls: int, period: int) -> Callable:
        """Instance decorator for rate-limiting calls."""

        def decorator(func: Callable) -> Callable:
            @wraps(func)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                self.wait_for_rate_limit(api_name, max_calls, period)
                return func(*args, **kwargs)

            return wrapper

        return decorator

    @staticmethod
    def generate_cache_key(prefix: str, params: Dict[str, Any]) -> str:
        """Generate a deterministic cache key from prefix and parameters."""
        param_str = json.dumps(params, sort_keys=True, default=str)
        param_hash = hashlib.md5(param_str.encode()).hexdigest()
        return f"{prefix}:{param_hash}"


class BlockchainDataIntegration:
    """Live blockchain RPC and smart contract inspection (Ethereum & Solana)."""

    DEFAULT_ETH_RPCS = [
        "https://ethereum-rpc.publicnode.com",
        "https://eth.llamarpc.com",
    ]
    DEFAULT_SOL_RPC = "https://api.mainnet-beta.solana.com"

    def __init__(self, manager: DataIntegrationManager, config: Dict[str, Any]):
        self.manager = manager
        self.logger = logging.getLogger("fin.data_integration.blockchain")
        self.config = config
        self.api_keys = {
            "etherscan": os.environ.get("ETHERSCAN_API_KEY", config.get("api_keys", {}).get("etherscan", "")),
            "infura": os.environ.get("INFURA_API_KEY", config.get("api_keys", {}).get("infura", "")),
        }
        self.supported_networks = config.get(
            "supported_networks", ["ethereum", "solana", "avalanche", "polygon", "bitcoin"]
        )
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": "FinChain-Intelligence-Network/0.3"})

    def _eth_rpc(self, method: str, params: Optional[List[Any]] = None) -> Optional[Any]:
        """Execute a JSON-RPC call against public Ethereum nodes (or Infura if configured)."""
        if self.manager.offline_mode:
            return None

        endpoints: List[str] = []
        if self.api_keys.get("infura") and not str(self.api_keys["infura"]).startswith("${"):
            endpoints.append(f"https://mainnet.infura.io/v3/{self.api_keys['infura']}")
        endpoints.extend(self.DEFAULT_ETH_RPCS)

        payload = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or []}
        self.manager.wait_for_rate_limit("eth_rpc", 10, 1)

        for url in endpoints:
            try:
                resp = self._session.post(url, json=payload, timeout=self.manager.timeout)
                resp.raise_for_status()
                body = resp.json()
                if "result" in body:
                    return body["result"]
            except Exception as exc:
                self.logger.debug("ETH RPC %s failed on %s: %s", method, url, exc)
        return None

    def get_network_status(self, network: str = "ethereum") -> Dict[str, Any]:
        """Fetch live network metrics (block height, gas price / slot)."""
        net = network.lower()
        if net not in self.supported_networks:
            return {"error": f"Unsupported network: {network}"}

        cache_key = self.manager.generate_cache_key(
            f"blockchain:status:{net}", {"bucket": int(time.time() / 60)}
        )
        return self.manager.get_with_cache(cache_key, self._fetch_network_status, net, ttl=60)

    def _fetch_network_status(self, network: str) -> Dict[str, Any]:
        if network == "ethereum":
            block_hex = self._eth_rpc("eth_blockNumber")
            gas_hex = self._eth_rpc("eth_gasPrice")
            if block_hex and gas_hex:
                block_num = int(block_hex, 16)
                gas_gwei = round(int(gas_hex, 16) / 1e9, 2)
                return {
                    "network": "ethereum",
                    "latest_block": block_num,
                    "gas_price_gwei": gas_gwei,
                    "congestion": "high" if gas_gwei > 40 else "moderate" if gas_gwei > 15 else "low",
                    "source": "live_rpc",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
            return {
                "network": "ethereum",
                "latest_block": None,
                "gas_price_gwei": 18.0,
                "congestion": "moderate",
                "source": "fallback",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }

        if network == "solana":
            if not self.manager.offline_mode:
                try:
                    self.manager.wait_for_rate_limit("sol_rpc", 5, 1)
                    resp = self._session.post(
                        self.DEFAULT_SOL_RPC,
                        json={"jsonrpc": "2.0", "id": 1, "method": "getEpochInfo"},
                        timeout=self.manager.timeout,
                    )
                    resp.raise_for_status()
                    res = resp.json().get("result")
                    if res:
                        return {
                            "network": "solana",
                            "absolute_slot": res.get("absoluteSlot"),
                            "block_height": res.get("blockHeight"),
                            "epoch": res.get("epoch"),
                            "transaction_count": res.get("transactionCount"),
                            "source": "live_rpc",
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                        }
                except Exception as exc:
                    self.logger.debug("Solana RPC failed: %s", exc)
            return {
                "network": "solana",
                "absolute_slot": None,
                "source": "fallback",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }

        return {
            "network": network,
            "status": "supported",
            "source": "metadata",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    def inspect_address(self, address: str, network: str = "ethereum") -> Dict[str, Any]:
        """Inspect an Ethereum address balance and detect EOA vs smart contract."""
        net = network.lower()
        if net not in self.supported_networks:
            return {"error": f"Unsupported network: {network}"}

        if net == "ethereum" and address.startswith("0x") and len(address) == 42:
            balance_hex = self._eth_rpc("eth_getBalance", [address, "latest"])
            code_hex = self._eth_rpc("eth_getCode", [address, "latest"])
            if balance_hex is not None and code_hex is not None:
                balance_eth = round(int(balance_hex, 16) / 1e18, 6)
                is_contract = code_hex not in ("0x", "0x0", "")
                bytecode_bytes = (len(code_hex) - 2) // 2 if is_contract else 0
                return {
                    "network": "ethereum",
                    "address": address,
                    "balance_eth": balance_eth,
                    "account_type": "smart_contract" if is_contract else "externally_owned_account",
                    "bytecode_size_bytes": bytecode_bytes,
                    "source": "live_rpc",
                }

        return {
            "network": net,
            "address": address,
            "account_type": "unknown",
            "source": "fallback",
        }

    def analyze_smart_contract(self, network: str, contract_address: str) -> Dict[str, Any]:
        """
        Inspect a smart contract on-chain (when possible) and run static
        bytecode heuristics (DELEGATECALL, SELFDESTRUCT, proxy size patterns).
        """
        net = network.lower()
        if net not in self.supported_networks:
            raise ValueError(f"Unsupported network: {network}")

        vulnerabilities: List[Dict[str, str]] = []
        warnings: List[str] = []
        recommendations: List[str] = []
        risk_score = 0.25
        source = "heuristic"
        bytecode_size = 0

        if net == "ethereum" and contract_address.startswith("0x") and len(contract_address) == 42:
            code_hex = self._eth_rpc("eth_getCode", [contract_address, "latest"])
            if code_hex is not None:
                source = "live_rpc"
                if code_hex in ("0x", "0x0", ""):
                    return {
                        "network": net,
                        "contract_address": contract_address,
                        "is_contract": False,
                        "risk_score": 0.1,
                        "vulnerability_count": 0,
                        "vulnerabilities": [],
                        "warnings": ["Address has no deployed bytecode (EOA or self-destructed)."],
                        "recommendations": ["Verify you supplied a deployed contract address."],
                        "source": source,
                        "analysis_timestamp": int(time.time()),
                    }
                raw = code_hex[2:].lower()
                bytecode_size = len(raw) // 2
                # Simple opcode byte checks (heuristic signal, not full disassembly)
                if "f4" in raw:
                    risk_score += 0.2
                    warnings.append("DELEGATECALL opcode detected (possible upgradeable proxy pattern).")
                    recommendations.append("Verify proxy admin timelock and multisig governance.")
                if "ff" in raw:
                    risk_score += 0.25
                    vulnerabilities.append(
                        {
                            "type": "selfdestruct_presence",
                            "severity": "medium",
                            "description": "Bytecode contains 0xff (SELFDESTRUCT) byte pattern.",
                        }
                    )
                    recommendations.append("Confirm contract cannot be unexpectedly terminated by privileged roles.")
                if bytecode_size < 200:
                    warnings.append("Minimal bytecode size consistent with EIP-1167 minimal proxy clone.")

        if not recommendations:
            recommendations.append("Verify source code on block explorer and review third-party audit reports.")
        recommendations.append("Check for reentrancy guards, access-control modifiers, and oracle manipulation protections.")

        return {
            "network": net,
            "contract_address": contract_address,
            "is_contract": True,
            "bytecode_size_bytes": bytecode_size,
            "analysis_timestamp": int(time.time()),
            "risk_score": round(min(0.95, risk_score), 2),
            "vulnerability_count": len(vulnerabilities),
            "vulnerabilities": vulnerabilities,
            "warnings": warnings,
            "recommendations": recommendations,
            "source": source,
        }


class FinancialDataIntegration:
    """Live cryptocurrency and market data via CoinGecko (keyless) & optional Alpha Vantage."""

    COINGECKO_BASE = "https://api.coingecko.com/api/v3"

    def __init__(self, manager: DataIntegrationManager, config: Dict[str, Any]):
        self.manager = manager
        self.logger = logging.getLogger("fin.data_integration.financial")
        self.config = config
        self.api_keys = {
            "alpha_vantage": os.environ.get("ALPHA_VANTAGE_API_KEY", config.get("api_keys", {}).get("alpha_vantage", "")),
            "coingecko": os.environ.get("COINGECKO_API_KEY", config.get("api_keys", {}).get("coingecko", "")),
        }
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": "FinChain-Intelligence-Network/0.3"})

    def get_crypto_price(self, coin_id: str) -> Dict[str, Any]:
        """Fetch live price, market cap, 24h volume, and 24h change for a coin."""
        cid = coin_id.lower().strip()
        cache_key = self.manager.generate_cache_key(
            "financial:crypto_price", {"coin_id": cid, "bucket": int(time.time() / 180)}
        )
        return self.manager.get_with_cache(cache_key, self._fetch_crypto_price, cid, ttl=180)

    def _fetch_crypto_price(self, coin_id: str) -> Dict[str, Any]:
        if not self.manager.offline_mode:
            try:
                self.manager.wait_for_rate_limit("coingecko", 10, 60)
                params: Dict[str, Any] = {
                    "ids": coin_id,
                    "vs_currencies": "usd",
                    "include_market_cap": "true",
                    "include_24hr_vol": "true",
                    "include_24hr_change": "true",
                }
                if self.api_keys.get("coingecko"):
                    params["x_cg_demo_api_key"] = self.api_keys["coingecko"]

                resp = self._session.get(
                    f"{self.COINGECKO_BASE}/simple/price",
                    params=params,
                    timeout=self.manager.timeout,
                )
                resp.raise_for_status()
                data = resp.json().get(coin_id)
                if data:
                    return {
                        "id": coin_id,
                        "price_usd": data.get("usd"),
                        "market_cap_usd": data.get("usd_market_cap"),
                        "volume_24h_usd": data.get("usd_24h_vol"),
                        "price_change_24h_percent": round(float(data.get("usd_24h_change", 0.0)), 2),
                        "source": "coingecko_live",
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    }
            except Exception as exc:
                self.logger.debug("CoinGecko price fetch failed for %s: %s", coin_id, exc)

        return {"id": coin_id, "source": "unavailable", "error": f"Could not fetch live price for {coin_id}"}

    def get_top_crypto_markets(self, limit: int = 8) -> List[Dict[str, Any]]:
        """Fetch top cryptocurrencies by market cap from CoinGecko."""
        cache_key = self.manager.generate_cache_key(
            "financial:top_crypto", {"limit": limit, "bucket": int(time.time() / 300)}
        )
        return self.manager.get_with_cache(cache_key, self._fetch_top_crypto, limit, ttl=300)

    def _fetch_top_crypto(self, limit: int) -> List[Dict[str, Any]]:
        if not self.manager.offline_mode:
            try:
                self.manager.wait_for_rate_limit("coingecko", 10, 60)
                resp = self._session.get(
                    f"{self.COINGECKO_BASE}/coins/markets",
                    params={
                        "vs_currency": "usd",
                        "order": "market_cap_desc",
                        "per_page": limit,
                        "page": 1,
                        "sparkline": "false",
                        "price_change_percentage": "24h,7d",
                    },
                    timeout=self.manager.timeout,
                )
                resp.raise_for_status()
                rows = resp.json()
                if isinstance(rows, list):
                    return [
                        {
                            "id": r.get("id"),
                            "symbol": str(r.get("symbol", "")).upper(),
                            "name": r.get("name"),
                            "price_usd": r.get("current_price"),
                            "market_cap_usd": r.get("market_cap"),
                            "change_24h_pct": round(float(r.get("price_change_percentage_24h") or 0.0), 2),
                            "change_7d_pct": round(
                                float(r.get("price_change_percentage_7d_in_currency") or 0.0), 2
                            ),
                            "source": "coingecko_live",
                        }
                        for r in rows
                    ]
            except Exception as exc:
                self.logger.debug("CoinGecko markets fetch failed: %s", exc)
        return []

    FALLBACK_FX: Dict[str, float] = {
        "USD": 1.0,
        "INR": 84.5,
        "EUR": 0.92,
        "GBP": 0.79,
        "SGD": 1.34,
        "JPY": 152.0,
    }

    ASSET_PROXIES: Dict[str, str] = {
        "stocks": "SPY",
        "bonds": "AGG",
        "crypto": "BTC-USD",
        "commodities": "GLD",
        "real_estate": "VNQ",
        "cash": "BIL",
    }

    def get_fx_rates(self, base: str = "USD") -> Dict[str, Any]:
        """Fetch live FX rates relative to USD (keyless open.er-api.com with fallback)."""
        b = base.upper()
        cache_key = self.manager.generate_cache_key("financial:fx", {"base": b, "bucket": int(time.time() / 3600)})
        return self.manager.get_with_cache(cache_key, self._fetch_fx_rates, b, ttl=3600)

    def _fetch_fx_rates(self, base: str) -> Dict[str, Any]:
        if not self.manager.offline_mode:
            try:
                self.manager.wait_for_rate_limit("open_er_api", 10, 60)
                resp = self._session.get(f"https://open.er-api.com/v6/latest/{base}", timeout=self.manager.timeout)
                resp.raise_for_status()
                data = resp.json()
                rates = data.get("rates")
                if isinstance(rates, dict) and "INR" in rates:
                    selected = {k: round(float(rates[k]), 4) for k in ("USD", "INR", "EUR", "GBP", "SGD", "JPY") if k in rates}
                    return {"base": base, "rates": selected, "source": "fx_live"}
            except Exception as exc:
                self.logger.debug("FX fetch failed: %s", exc)
        return {"base": base, "rates": dict(self.FALLBACK_FX), "source": "fallback"}

    def get_multi_asset_history(self, period: str = "6mo") -> Dict[str, Any]:
        """
        Fetch historical daily closes via yfinance for representative multi-asset proxies
        (SPY, AGG, BTC-USD, GLD, VNQ, BIL) to power empirical Markowitz optimization & backtesting.
        """
        cache_key = self.manager.generate_cache_key(
            "financial:yfinance_multi_asset", {"period": period, "bucket": int(time.time() / 1800)}
        )
        return self.manager.get_with_cache(cache_key, self._fetch_multi_asset_history, period, ttl=1800)

    def _fetch_multi_asset_history(self, period: str) -> Dict[str, Any]:
        if self.manager.offline_mode:
            return {"source": "fallback", "available": False}
        try:
            import pandas as pd
            import yfinance as yf

            tickers = list(self.ASSET_PROXIES.values())
            raw = yf.download(tickers, period=period, auto_adjust=True, progress=False, threads=True)
            if raw is None or raw.empty:
                return {"source": "fallback", "available": False}

            closes = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
            inv_map = {v: k for k, v in self.ASSET_PROXIES.items()}
            closes = closes.rename(columns=inv_map)
            ordered = [a for a in self.ASSET_PROXIES.keys() if a in closes.columns]
            if len(ordered) < 4:
                return {"source": "fallback", "available": False}

            closes = closes[ordered].ffill().dropna()
            returns = closes.pct_change().dropna()
            if len(returns) < 20:
                return {"source": "fallback", "available": False}

            return {
                "available": True,
                "source": "yfinance_live",
                "period": period,
                "assets": ordered,
                "dates": [d.strftime("%Y-%m-%d") for d in returns.index],
                "daily_returns": {col: [float(x) for x in returns[col].values] for col in ordered},
                "annualized_returns": {col: float(returns[col].mean() * 252) for col in ordered},
                "annualized_cov": (returns.cov() * 252).values.tolist(),
            }
        except Exception as exc:
            self.logger.debug("yfinance multi-asset fetch failed: %s", exc)
            return {"source": "fallback", "available": False}


class DeFiDataIntegration:
    """Live DeFi TVL and yield data via DeFiLlama (keyless public API)."""

    LLAMA_BASE = "https://api.llama.fi"
    YIELDS_BASE = "https://yields.llama.fi"

    FALLBACK_PROTOCOLS: Dict[str, Dict[str, Any]] = {
        "aave": {"name": "Aave", "tvl": 12_500_000_000, "category": "Lending", "change_1d": 1.2, "chains": ["Ethereum", "Polygon", "Arbitrum"]},
        "uniswap": {"name": "Uniswap", "tvl": 5_400_000_000, "category": "Dexes", "change_1d": 0.8, "chains": ["Ethereum", "Arbitrum", "Base"]},
        "lido": {"name": "Lido", "tvl": 24_000_000_000, "category": "Liquid Staking", "change_1d": 0.5, "chains": ["Ethereum"]},
        "curve": {"name": "Curve DEX", "tvl": 2_100_000_000, "category": "Dexes", "change_1d": -0.4, "chains": ["Ethereum", "Arbitrum"]},
        "compound": {"name": "Compound Finance", "tvl": 2_300_000_000, "category": "Lending", "change_1d": 0.6, "chains": ["Ethereum", "Base"]},
    }

    def __init__(self, manager: DataIntegrationManager, config: Dict[str, Any]):
        self.manager = manager
        self.logger = logging.getLogger("fin.data_integration.defi")
        self.config = config
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": "FinChain-Intelligence-Network/0.3"})

    def get_protocol_metrics(self, protocol: str) -> Dict[str, Any]:
        """Fetch live TVL and chain breakdown for a DeFi protocol from DeFiLlama."""
        slug = protocol.lower().strip().replace(" ", "-")
        cache_key = self.manager.generate_cache_key(
            "defi:protocol", {"slug": slug, "bucket": int(time.time() / 300)}
        )
        return self.manager.get_with_cache(cache_key, self._fetch_protocol_metrics, slug, ttl=300)

    def _fetch_protocol_metrics(self, slug: str) -> Dict[str, Any]:
        if not self.manager.offline_mode:
            try:
                self.manager.wait_for_rate_limit("defillama", 10, 10)
                resp = self._session.get(f"{self.LLAMA_BASE}/protocol/{slug}", timeout=self.manager.timeout)
                if resp.status_code == 200:
                    data = resp.json()
                    tvl_series = data.get("tvl") or []
                    latest_tvl = tvl_series[-1].get("totalLiquidityUSD", 0) if tvl_series else 0
                    chain_tvls = data.get("currentChainTvls") or {}
                    non_chain_keys = {"borrowed", "staking", "pool2", "treasury", "vesting", "offers", "dcAndLsOverlap"}
                    top_chains = sorted(
                        [
                            (k, v)
                            for k, v in chain_tvls.items()
                            if isinstance(v, (int, float)) and "-" not in k and k.lower() not in non_chain_keys
                        ],
                        key=lambda x: x[1],
                        reverse=True,
                    )[:5]
                    return {
                        "protocol": data.get("name", slug),
                        "slug": slug,
                        "category": data.get("category", "DeFi"),
                        "tvl_usd": round(float(latest_tvl), 2),
                        "chains": [c[0] for c in top_chains],
                        "top_chain_tvls": {c[0]: round(float(c[1]), 2) for c in top_chains},
                        "mcap_usd": data.get("mcap"),
                        "source": "defillama_live",
                    }
            except Exception as exc:
                self.logger.debug("DeFiLlama protocol fetch failed for %s: %s", slug, exc)

        fb = self.FALLBACK_PROTOCOLS.get(slug)
        if fb:
            return {
                "protocol": fb["name"],
                "slug": slug,
                "category": fb["category"],
                "tvl_usd": fb["tvl"],
                "chains": fb["chains"],
                "source": "fallback",
            }
        return {"protocol": slug, "error": f"Protocol '{slug}' not found", "source": "fallback"}

    def get_top_protocols(self, limit: int = 8) -> List[Dict[str, Any]]:
        """Fetch top DeFi protocols by TVL."""
        cache_key = self.manager.generate_cache_key(
            "defi:top_protocols", {"limit": limit, "bucket": int(time.time() / 300)}
        )
        return self.manager.get_with_cache(cache_key, self._fetch_top_protocols, limit, ttl=300)

    def _fetch_top_protocols(self, limit: int) -> List[Dict[str, Any]]:
        if not self.manager.offline_mode:
            try:
                self.manager.wait_for_rate_limit("defillama", 10, 10)
                resp = self._session.get(f"{self.LLAMA_BASE}/protocols", timeout=self.manager.timeout)
                resp.raise_for_status()
                items = resp.json()
                if isinstance(items, list):
                    valid = [p for p in items if isinstance(p.get("tvl"), (int, float)) and p["tvl"] > 0]
                    valid.sort(key=lambda x: x["tvl"], reverse=True)
                    return [
                        {
                            "name": p.get("name"),
                            "slug": p.get("slug"),
                            "category": p.get("category"),
                            "tvl_usd": round(float(p["tvl"]), 2),
                            "change_1d_pct": round(float(p.get("change_1d") or 0.0), 2),
                            "change_7d_pct": round(float(p.get("change_7d") or 0.0), 2),
                            "source": "defillama_live",
                        }
                        for p in valid[:limit]
                    ]
            except Exception as exc:
                self.logger.debug("DeFiLlama top protocols fetch failed: %s", exc)

        return [
            {
                "name": v["name"],
                "slug": k,
                "category": v["category"],
                "tvl_usd": v["tvl"],
                "change_1d_pct": v["change_1d"],
                "source": "fallback",
            }
            for k, v in list(self.FALLBACK_PROTOCOLS.items())[:limit]
        ]


class NewsDataIntegration:
    """Live financial and crypto news via CryptoCompare (keyless) or NewsAPI."""

    def __init__(self, manager: DataIntegrationManager, config: Dict[str, Any]):
        self.manager = manager
        self.logger = logging.getLogger("fin.data_integration.news")
        self.config = config
        self.api_keys = {
            "news_api": os.environ.get("NEWS_API_KEY", config.get("api_keys", {}).get("news_api", "")),
        }
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": "FinChain-Intelligence-Network/0.3"})

    def get_financial_news(self, query: str = "crypto", limit: int = 5) -> List[Dict[str, Any]]:
        """Fetch recent financial/crypto news articles matching a topic."""
        cache_key = self.manager.generate_cache_key(
            "news:financial", {"query": query.lower(), "limit": limit, "bucket": int(time.time() / 600)}
        )
        return self.manager.get_with_cache(cache_key, self._fetch_financial_news, query, limit, ttl=600)

    def _fetch_financial_news(self, query: str, limit: int) -> List[Dict[str, Any]]:
        if self.manager.offline_mode:
            return []

        # 1. Use NewsAPI if key is configured
        if self.api_keys.get("news_api") and not str(self.api_keys["news_api"]).startswith("${"):
            try:
                self.manager.wait_for_rate_limit("news_api", 20, 60)
                from_date = (datetime.now(timezone.utc) - timedelta(days=7)).strftime("%Y-%m-%d")
                resp = self._session.get(
                    "https://newsapi.org/v2/everything",
                    params={
                        "q": query,
                        "from": from_date,
                        "sortBy": "relevancy",
                        "language": "en",
                        "pageSize": limit,
                        "apiKey": self.api_keys["news_api"],
                    },
                    timeout=self.manager.timeout,
                )
                resp.raise_for_status()
                articles = resp.json().get("articles", [])
                return [
                    {
                        "title": a.get("title", ""),
                        "source": a.get("source", {}).get("name", "NewsAPI"),
                        "url": a.get("url", ""),
                        "published_at": a.get("publishedAt", ""),
                        "summary": (a.get("description") or "")[:240],
                    }
                    for a in articles[:limit]
                ]
            except Exception as exc:
                self.logger.debug("NewsAPI failed: %s", exc)

        # 2. Keyless public CryptoCompare news feed
        try:
            self.manager.wait_for_rate_limit("cryptocompare_news", 10, 60)
            resp = self._session.get(
                "https://min-api.cryptocompare.com/data/v2/news/",
                params={"lang": "EN"},
                timeout=self.manager.timeout,
            )
            resp.raise_for_status()
            items = resp.json().get("Data", [])
            terms = [t for t in query.lower().split() if len(t) > 2]
            scored = []
            for item in items:
                text = f"{item.get('title', '')} {item.get('body', '')} {item.get('categories', '')}".lower()
                score = sum(1 for t in terms if t in text)
                scored.append((score, item))
            scored.sort(key=lambda x: x[0], reverse=True)
            selected = [it for _, it in scored[:limit]]
            return [
                {
                    "title": a.get("title", ""),
                    "source": a.get("source_info", {}).get("name") or a.get("source", "CryptoCompare"),
                    "url": a.get("url", ""),
                    "published_at": datetime.fromtimestamp(
                        int(a.get("published_on", 0)), tz=timezone.utc
                    ).isoformat()
                    if a.get("published_on")
                    else "",
                    "summary": (a.get("body") or "")[:220],
                }
                for a in selected
            ]
        except Exception as exc:
            self.logger.debug("CryptoCompare news failed: %s", exc)
            return []

    BULLISH_TERMS = {
        "surge", "rally", "growth", "adoption", "bullish", "record", "approval", "approved",
        "partnership", "launch", "upgrade", "profit", "inflow", "expansion", "breakout", "gain",
    }
    BEARISH_TERMS = {
        "hack", "exploit", "crash", "lawsuit", "ban", "drop", "plunge", "bearish", "outflow",
        "fraud", "insolvency", "default", "penalty", "fine", "vulnerability", "decline", "risk",
    }

    def score_headline_sentiment(self, articles: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compute financial lexicon sentiment across fetched news headlines."""
        if not articles:
            return {"label": "neutral", "score": 0.0, "article_count": 0, "scored_articles": []}

        scored = []
        total = 0.0
        for art in articles:
            text = f"{art.get('title', '')} {art.get('summary', '')}".lower()
            words = set(text.replace(".", " ").replace(",", " ").split())
            pos = len(words & self.BULLISH_TERMS)
            neg = len(words & self.BEARISH_TERMS)
            s = (pos - neg) / max(1, pos + neg) if (pos + neg) > 0 else 0.0
            label = "bullish" if s > 0.15 else "bearish" if s < -0.15 else "neutral"
            total += s
            scored.append({**art, "sentiment_score": round(s, 2), "sentiment_label": label})

        avg = round(total / len(scored), 2)
        agg_label = "bullish" if avg > 0.12 else "bearish" if avg < -0.12 else "neutral"
        return {
            "label": agg_label,
            "score": avg,
            "article_count": len(scored),
            "scored_articles": scored,
        }


class RegulatoryDataIntegration:
    """Structured regulatory intelligence across major global jurisdictions."""

    def __init__(self, manager: DataIntegrationManager, config: Dict[str, Any]):
        self.manager = manager
        self.logger = logging.getLogger("fin.data_integration.regulatory")
        self.config = config
        self.supported_jurisdictions = config.get(
            "jurisdictions_to_track", ["us", "eu", "uk", "sg", "in", "jp"]
        )

    def get_regulations(self, jurisdiction: str) -> List[Dict[str, Any]]:
        j = jurisdiction.lower()
        if j not in self.supported_jurisdictions:
            raise ValueError(f"Unsupported jurisdiction: {jurisdiction}")
        cache_key = self.manager.generate_cache_key("regulatory:regulations", {"jurisdiction": j})
        return self.manager.get_with_cache(cache_key, self._fetch_regulations, j)

    def _fetch_regulations(self, jurisdiction: str) -> List[Dict[str, Any]]:
        catalog: Dict[str, List[Dict[str, Any]]] = {
            "us": [
                {
                    "id": "bsa_aml",
                    "name": "Bank Secrecy Act / AML & Travel Rule",
                    "enforcing_body": "FinCEN",
                    "key_requirements": ["CIP/KYC", "SAR filing", "Travel Rule ($3,000+ transfers)"],
                },
                {
                    "id": "sec_digital_assets",
                    "name": "Federal Securities Laws (Howey Test)",
                    "enforcing_body": "SEC / CFTC",
                    "key_requirements": ["Securities registration or exemption", "Custody & disclosure", "Market integrity"],
                },
            ],
            "eu": [
                {
                    "id": "mica",
                    "name": "Markets in Crypto-Assets Regulation (MiCA)",
                    "enforcing_body": "ESMA / EBA",
                    "key_requirements": ["CASP authorization", "ART/EMT reserve backing", "Whitepaper disclosure"],
                },
                {
                    "id": "dora",
                    "name": "Digital Operational Resilience Act (DORA)",
                    "enforcing_body": "ESAs",
                    "key_requirements": ["ICT risk management", "Incident reporting", "Third-party resilience testing"],
                },
            ],
            "uk": [
                {
                    "id": "fca_crypto",
                    "name": "FCA Cryptoasset Registration & Financial Promotions Regime",
                    "enforcing_body": "FCA",
                    "key_requirements": ["MLR registration", "Risk warnings & cooling-off", "Consumer Duty"],
                }
            ],
            "sg": [
                {
                    "id": "psa_dpt",
                    "name": "Payment Services Act (Digital Payment Token Framework)",
                    "enforcing_body": "MAS",
                    "key_requirements": ["MPI licensing", "Customer asset segregation", "AML/CFT controls"],
                }
            ],
            "in": [
                {
                    "id": "pmla_vda",
                    "name": "PMLA VDA Service Provider Reporting & Tax Regime",
                    "enforcing_body": "FIU-IND / CBDT / RBI / SEBI",
                    "key_requirements": ["FIU-IND registration", "KYC & STR reporting", "30% VDA tax & 1% TDS"],
                }
            ],
            "jp": [
                {
                    "id": "psa_fia_jp",
                    "name": "Payment Services Act & Financial Instruments Act",
                    "enforcing_body": "FSA",
                    "key_requirements": ["Exchange registration", "Cold wallet segregation", "Stablecoin trust backing"],
                }
            ],
        }
        return catalog.get(jurisdiction, [])
