# FinChain Intelligence Network (FIN)

![Version](https://img.shields.io/badge/version-0.4.0-blue)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Package Manager](https://img.shields.io/badge/managed%20by-uv-blueviolet)
![License](https://img.shields.io/badge/license-MIT-green)
![Gradio](https://img.shields.io/badge/Gradio-UI-ff69b4)

**An autonomous multi-agent financial intelligence, blockchain analytics, quantitative portfolio optimization, and regulatory compliance network — managed with `uv`.**

## Architecture

![System Architecture](system_architecture_diagram.png)

FIN coordinates five tool-using specialist agents through a supervisor orchestrator (`FinChainOrchestrator`):

1. **Supervisor Planning** — Decomposes user queries into specialist sub-tasks (using an LLM supervisor when configured, or an intent/entity router out of the box).
2. **Parallel Agent Execution** — Dispatches sub-tasks concurrently via `asyncio.gather`. Each agent runs a genuine **ReAct tool-calling loop** (when an LLM API key is configured) or an **autonomous live-tool execution pipeline** (zero API keys required).
3. **Cross-Agent Handoffs** — Automatically triggers follow-up specialist checks when alerts or cross-domain risks surface (e.g., smart-contract alerts triggering regulatory compliance review).
4. **Executive Synthesis & Trace** — Combines deduplicated insights, recommendations, interactive Plotly charts, and a full tool-call execution trace.

## Specialized Agents & Live Tools

| Agent | Live & Quantitative Tools |
|---|---|
| **BlockchainAnalyst** | Live Ethereum & Solana JSON-RPC telemetry (block height, gas gwei, epoch/slot), live address balance & EOA/contract detection, smart-contract bytecode risk heuristics, address monitoring |
| **CryptoEconomics** | Live DeFiLlama TVL & protocol metrics, live CoinGecko prices & market caps, quantitative tokenomics sustainability/inflation/burn modeling, DeFi yield risk scoring |
| **FinTechNavigator** | Live CryptoCompare / NewsAPI financial headlines, fintech sector growth modeling (embedded finance, RWAs, DeFi, BNPL), ISO 20022 & stablecoin payment rail comparison, Open Banking API guidance |
| **MLInvestmentStrategist** | Live **`yfinance`** empirical **SciPy SLSQP Markowitz** portfolio optimization, historical backtest (Sortino, max drawdown, 95% VaR), CSV holdings concentration (HHI) & multi-currency rebalancing, **scikit-learn Ridge** trend scoring |
| **RegulatoryCompliance** | Multi-jurisdictional regulatory intelligence (US, EU MiCA/DORA/GDPR, UK FCA, SG MAS, India PMLA/DPDP/RBI/SEBI), AML/KYC/Travel Rule transaction risk scoring, ISO 27001 / PCI-DSS / NIST / RBI report generation |

## Trust Layer, History & Evidence Packs

- **Trust Layer & Data Lineage:** Every run records exact provenance (`live_rpc`, `defillama_live`, `coingecko_live`, `yfinance_live`, `fx_live`, or `fallback`) and surfaces explicit research caveats.
- **Persisted Research History:** Every multi-agent run is saved as an immutable SQLite record (`data/research_history.db`) viewable in the Gradio **Research History** tab.
- **Evidence Packs:** Export any run into a self-contained HTML report + JSON audit bundle via the web UI or `--export-pack` in the CLI.
- **CSV Holdings & Multi-Currency:** Upload a CSV (`symbol,asset_class,value_usd` — see `data/sample_holdings.csv`) and select `USD`, `INR`, `EUR`, `GBP`, `SGD`, or `JPY` to compute drift, concentration (HHI), and exact rebalancing trades.

## Quick Start with `uv`

### 1. Install `uv` (if not already installed)

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 2. Sync the environment

```bash
git clone https://github.com/RiturajSingh2004/FinChain-Intelligence-Network.git
cd FinChain-Intelligence-Network
uv sync
```

### 3. Optional: Enable LLM-Powered ReAct Reasoning

FIN works out of the box with zero API keys using its autonomous live-tool engine. To enable full LLM-driven ReAct planning, tool calling, and synthesis, copy `.env.example` to `.env` and set any OpenAI-compatible key:

```bash
cp .env.example .env
# Set OPENAI_API_KEY, GEMINI_API_KEY, GROQ_API_KEY, or LLM_BASE_URL (e.g. Ollama)
```

### 4. Run FIN

```bash
# Single CLI query with full tool-call trace, INR currency, CSV holdings, and Evidence Pack export
uv run fin-cli --query "Analyze Aave TVL, Ethereum gas, and rebalance my portfolio" --risk-profile aggressive --currency INR --holdings-csv data/sample_holdings.csv --trace --export-pack

# Interactive CLI
uv run fin-cli --interactive

# Launch the Gradio Web Dashboard (http://127.0.0.1:7860)
uv run fin-web

# System health check
uv run fin-launch --mode health

# Run tests and deterministic agent evaluation suite
uv run pytest -v
uv run python evals/run_evals.py

# Docker deployment
docker build -t finchain-intelligence-network .
docker run -p 7860:7860 finchain-intelligence-network
```

## Programmatic Usage

```python
from config import initialize_fin_network

orchestrator = initialize_fin_network()
response = orchestrator.process_query(
    "Evaluate Ethereum DeFi smart contract risks and EU MiCA compliance",
    risk_profile="moderate",
)
print(response["executive_summary"])
```

## Development & Testing

```bash
# Run the test suite
uv run pytest -v

# Lint with ruff
uv run ruff check .
```

## License

MIT License — see [LICENSE](LICENSE).
