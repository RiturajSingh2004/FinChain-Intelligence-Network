"""
Comprehensive Test Suite for FinChain Intelligence Network (FIN)

Covers BaseAgent (including LLM ReAct tool-calling loop), DataIntegrationManager,
all 5 specialized agents, FinChainOrchestrator (planning, handoffs, synthesis),
network bootstrap, and Gradio interface callbacks.
"""

import asyncio
import json
import logging
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

logging.disable(logging.CRITICAL)

from agents.blockchain_analyst.blockchain_analyst import BlockchainAnalyst
from agents.crypto_economics.crypto_economics import CryptoEconomics
from agents.fintech_navigator.fintech_navigator import FinTechNavigator
from agents.ml_investment_strategist.ml_investment_strategist import MLInvestmentStrategist
from agents.regulatory_compliance.regulatory_compliance import RegulatoryCompliance
from config import initialize_fin_network
from fin.base_agent import BaseAgent
from fin.data_integration import DataIntegrationManager
from fin.llm import LLMClient
from fin.orchestrator import FinChainOrchestrator


class TestBaseAgentAndReAct(unittest.TestCase):
    """Test BaseAgent interface, tool registration, and LLM ReAct tool-calling loop."""

    def setUp(self):
        class DemoAgent(BaseAgent):
            def _initialize_agent(self):
                super()._initialize_agent()
                self.register_tool(
                    name="double_value",
                    description="Double an integer.",
                    parameters={
                        "type": "object",
                        "properties": {"x": {"type": "integer"}},
                        "required": ["x"],
                    },
                    func=lambda x: {"doubled": x * 2},
                )

            def get_capabilities(self):
                return ["capability1", "capability2"]

        self.agent = DemoAgent(
            "test_agent",
            "Test Agent Description",
            llm_client=LLMClient({"disable_llm": True}),
        )

    def test_initialization_and_health(self):
        self.assertEqual(self.agent.name, "test_agent")
        self.assertEqual(self.agent.description, "Test Agent Description")
        health = self.agent.health_check()
        self.assertEqual(health["status"], "healthy")
        self.assertIn("double_value", health["tools_registered"])

    def test_tool_execution(self):
        rec = asyncio.run(self.agent.call_tool("double_value", x=21))
        self.assertTrue(rec.success)
        self.assertEqual(rec.result, {"doubled": 42})

    def test_llm_react_tool_calling_loop(self):
        """Verify BaseAgent executes a multi-step LLM tool-calling loop end to end."""
        mock_llm = MagicMock(spec=LLMClient)
        mock_llm.is_available = True
        mock_llm.provider = "mock"
        mock_llm.model = "mock-model"

        tool_call_obj = SimpleNamespace(
            id="call_1",
            function=SimpleNamespace(name="double_value", arguments='{"x": 15}'),
        )
        step1_msg = SimpleNamespace(content="", tool_calls=[tool_call_obj])
        step2_msg = SimpleNamespace(
            content=json.dumps(
                {
                    "insights": ["Doubling 15 yields 30."],
                    "recommendations": ["Use 30 as the target value."],
                    "confidence": 0.95,
                    "summary": "Computed 30 via tool.",
                }
            ),
            tool_calls=[],
        )
        mock_llm.chat_with_tools = AsyncMock(side_effect=[step1_msg, step2_msg])
        self.agent.llm_client = mock_llm

        res = self.agent.process_query("Double 15 for me")
        self.assertEqual(res["mode"], "llm_agentic")
        self.assertEqual(res["insights"], ["Doubling 15 yields 30."])
        self.assertEqual(len(res["tool_calls"]), 1)
        self.assertEqual(res["tool_calls"][0]["result"], {"doubled": 30})


class TestAllFiveAgents(unittest.TestCase):
    """Test all 5 specialized agents in deterministic offline tool mode."""

    def setUp(self):
        self.dm = DataIntegrationManager({"offline_mode": True})
        self.llm = LLMClient({"disable_llm": True})

    def test_blockchain_analyst(self):
        agent = BlockchainAnalyst(data_manager=self.dm, llm_client=self.llm)
        res = agent.process_query("Check smart contract security and Ethereum gas")
        self.assertGreater(len(res["insights"]), 0)
        self.assertIn("alerts", res)
        self.assertGreater(len(res["tool_calls"]), 0)

        contract = agent.analyze_contract("0x1234567890abcdef1234567890abcdef12345678", "ethereum")
        self.assertIn("risk_score", contract)

        mon = agent.monitor_address("0x1234567890abcdef", "ethereum")
        self.assertEqual(mon["status"], "monitoring")
        err = agent.monitor_address("0x1234567890abcdef", "unsupported")
        self.assertIn("error", err)

    def test_crypto_economics(self):
        agent = CryptoEconomics(data_manager=self.dm, llm_client=self.llm)
        res = agent.process_query("Evaluate Aave and Uniswap DeFi TVL and tokenomics")
        self.assertGreater(len(res["insights"]), 0)
        self.assertIn("defi_tvl_data", res)
        self.assertGreater(len(res["defi_tvl_data"]), 0)

        model = agent.evaluate_token_model(
            {"max_supply": 1_000_000, "initial_supply": 500_000, "emission_rate": 10_000, "utility_score": 0.8, "burn_rate": 0.03}
        )
        self.assertTrue(model["is_deflationary"])
        self.assertGreaterEqual(model["sustainability_score"], 0.8)

        opp = agent.analyze_defi_opportunity("aave", "lending")
        self.assertEqual(opp["protocol"], "aave")
        self.assertIn("estimated_annual_yield", opp)

    def test_fintech_navigator(self):
        agent = FinTechNavigator(data_manager=self.dm, llm_client=self.llm)
        res = agent.process_query("Analyze embedded finance trends, real-time payment rails, and open banking APIs")
        self.assertGreater(len(res["insights"]), 0)
        self.assertGreater(len(res["trends"]), 0)

        impact = agent.get_regulatory_impact("Europe")
        self.assertGreaterEqual(impact["total_regulations"], 1)

    def test_ml_investment_strategist(self):
        agent = MLInvestmentStrategist(data_manager=self.dm, llm_client=self.llm)
        for profile in ("conservative", "moderate", "aggressive"):
            opt = agent.optimize_portfolio(profile)
            alloc = opt["portfolio_allocation"]
            self.assertAlmostEqual(sum(alloc.values()), 100.0, places=1)
            self.assertGreater(opt["portfolio_metrics"]["sharpe_ratio"], 0.0)

        # Aggressive should allocate more to crypto + stocks than conservative
        cons = agent.optimize_portfolio("conservative")["portfolio_allocation"]
        aggr = agent.optimize_portfolio("aggressive")["portfolio_allocation"]
        self.assertGreater(aggr["stocks"] + aggr["crypto"], cons["stocks"] + cons["crypto"])

        res = agent.process_query("Optimize my portfolio for an aggressive risk profile and analyze BTC")
        self.assertIsNotNone(res["portfolio_allocation"])
        self.assertIsNotNone(res["portfolio_metrics"])

    def test_regulatory_compliance(self):
        agent = RegulatoryCompliance(data_manager=self.dm, llm_client=self.llm)
        res = agent.process_query("What are EU MiCA and India PMLA compliance requirements for a crypto transfer?")
        self.assertGreater(len(res["insights"]), 0)
        self.assertGreater(len(res["compliance_requirements"]), 0)

        tx = agent.assess_transaction_compliance(
            {
                "origin_jurisdiction": "us",
                "destination_jurisdiction": "eu",
                "asset_type": "cryptocurrency",
                "amount": 15000,
                "party_type": "business",
            }
        )
        self.assertIn(tx["overall_risk"], ("medium", "high"))
        self.assertIn("Ultimate Beneficial Ownership (UBO) verification", tx["required_checks"])

        report = agent.generate_compliance_report("iso_27001", {"jurisdiction": "eu"})
        self.assertEqual(report["framework"]["code"], "iso_27001")
        self.assertGreater(len(report["compliance_actions"]), 0)


class TestOrchestratorAndBootstrap(unittest.TestCase):
    """Test full network initialization, parallel orchestration, and cross-agent handoffs."""

    def test_full_network_bootstrap_and_handoff(self):
        orchestrator = initialize_fin_network(
            {"data_integration": {"offline_mode": True}, "llm": {"disable_llm": True}}
        )
        self.assertEqual(len(orchestrator.get_registered_agents()), 5)

        res = orchestrator.process_query(
            "Analyze Ethereum DeFi smart contract security risks before launching a token platform",
            risk_profile="moderate",
        )
        self.assertIn("blockchain_analyst", res["agents_consulted"])
        self.assertTrue(res["executive_summary"])
        self.assertIn("execution_trace", res)
        self.assertGreater(len(res["insights"]), 0)

    def test_orchestrator_with_mock_agents(self):
        orchestrator = FinChainOrchestrator(llm_client=LLMClient({"disable_llm": True}))

        mock_agent1 = MagicMock(spec=BaseAgent)
        mock_agent1.name = "mock_agent1"
        mock_agent1.process_query.return_value = {
            "insights": ["Insight 1", "Insight 2"],
            "recommendations": ["Recommendation 1"],
            "confidence": 0.8,
        }
        mock_agent2 = MagicMock(spec=BaseAgent)
        mock_agent2.name = "mock_agent2"
        mock_agent2.process_query.return_value = {
            "insights": ["Insight 3"],
            "recommendations": ["Recommendation 2", "Recommendation 3"],
            "confidence": 0.6,
        }

        orchestrator.register_agent(mock_agent1)
        orchestrator.register_agent(mock_agent2)

        with patch.object(
            orchestrator, "_identify_relevant_agents", return_value=["mock_agent1", "mock_agent2"]
        ):
            response = orchestrator.process_query("test query")
            self.assertEqual(response["agents_consulted"], ["mock_agent1", "mock_agent2"])
            self.assertEqual(len(response["insights"]), 3)
            self.assertEqual(len(response["recommendations"]), 3)
            self.assertAlmostEqual(response["confidence"], 0.7, places=2)


class TestDataIntegration(unittest.TestCase):
    """Test DataIntegrationManager caching and key generation."""

    def setUp(self):
        self.dm = DataIntegrationManager({"cache_ttl": 60, "offline_mode": True})

    def test_caching_and_keys(self):
        mock_fetch = MagicMock(return_value={"data": "test"})
        r1 = self.dm.get_with_cache("k1", mock_fetch, "a", b=2)
        r2 = self.dm.get_with_cache("k1", mock_fetch, "a", b=2)
        mock_fetch.assert_called_once_with("a", b=2)
        self.assertEqual(r1, r2)

        k1 = self.dm.generate_cache_key("p", {"a": 1, "b": 2})
        k2 = self.dm.generate_cache_key("p", {"b": 2, "a": 1})
        k3 = self.dm.generate_cache_key("p", {"a": 1, "b": 3})
        self.assertEqual(k1, k2)
        self.assertNotEqual(k1, k3)


class TestGradioInterface(unittest.TestCase):
    """Test Gradio callbacks, Plotly charts, Trust Layer, and Evidence Pack export."""

    def test_process_query_and_charts(self):
        import tempfile

        from gradio_app import build_analytics_chart, build_backtest_chart, process_query, run_ui_query

        with tempfile.TemporaryDirectory() as tmpdir:
            orch = initialize_fin_network(
                {
                    "data_integration": {"offline_mode": True},
                    "llm": {"disable_llm": True},
                    "history_db_path": f"{tmpdir}/hist.db",
                    "evidence_pack_dir": f"{tmpdir}/packs",
                }
            )
            with patch("gradio_app.initialize_fin_network", return_value=orch):
                html_out, json_out = process_query("Optimize my investment portfolio", "Conservative")
                self.assertIn("FinChain Intelligence Network Analysis", html_out)
                parsed = json.loads(json_out)
                self.assertIn("portfolio_allocation", parsed)
                self.assertIn("trust_report", parsed)
                self.assertIsNotNone(build_analytics_chart(parsed))
                self.assertIsNotNone(build_backtest_chart(parsed))

                ui_html, ui_fig, ui_bt, ui_trust, ui_trace, ui_files, ui_hist, ui_json = run_ui_query(
                    "Analyze Aave DeFi TVL and optimize my portfolio",
                    "Moderate",
                    "INR",
                    "data/sample_holdings.csv",
                )
                self.assertIn("FinChain Intelligence Network Analysis", ui_html)
                self.assertIn("Trust Layer Verification", ui_trust)
                self.assertIn("Supervisor Plan", ui_trace)
                self.assertIn("Persisted Read-Only Research History", ui_hist)
                self.assertIsNotNone(ui_fig)
                self.assertIsNotNone(ui_bt)
                self.assertEqual(len(ui_files), 2)
                parsed_ui = json.loads(ui_json)
                self.assertEqual(parsed_ui["currency"], "INR")
                self.assertIsNotNone(parsed_ui["holdings_analysis"])
                self.assertGreater(len(parsed_ui["holdings_analysis"]["rebalance_actions"]), 0)


class TestTrustSentimentAndHoldings(unittest.TestCase):
    """Test v0.4 Trust Layer, news sentiment, FX rates, and CSV holdings rebalancing."""

    def test_news_sentiment_and_fx(self):
        dm = DataIntegrationManager({"offline_mode": True})
        sent = dm.news_data.score_headline_sentiment(
            [
                {"title": "Major ETF approval sparks institutional crypto rally", "summary": "Record inflow and growth"},
                {"title": "DeFi bridge hack triggers exploit risk warning", "summary": "Security vulnerability found"},
            ]
        )
        self.assertEqual(sent["article_count"], 2)
        self.assertEqual(sent["scored_articles"][0]["sentiment_label"], "bullish")
        self.assertEqual(sent["scored_articles"][1]["sentiment_label"], "bearish")

        fx = dm.financial_data.get_fx_rates("USD")
        self.assertIn("INR", fx["rates"])
        self.assertGreater(fx["rates"]["INR"], 50.0)

    def test_holdings_rebalancing_and_history(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            orch = initialize_fin_network(
                {
                    "data_integration": {"offline_mode": True},
                    "llm": {"disable_llm": True},
                    "history_db_path": os.path.join(tmpdir, "history.db"),
                    "evidence_pack_dir": os.path.join(tmpdir, "packs"),
                }
            )
            res = orch.process_query(
                "Review my portfolio risk and rebalance",
                risk_profile="conservative",
                currency="EUR",
                holdings="data/sample_holdings.csv",
            )
            self.assertEqual(res["currency"], "EUR")
            self.assertIn("trust_report", res)
            self.assertTrue(res["run_id"].startswith("run_"))
            stored = orch.history_store.get_run(res["run_id"])
            self.assertIsNotNone(stored)
            self.assertEqual(stored["run_id"], res["run_id"])

            html_path, json_path = orch.export_evidence_pack(res)
            self.assertTrue(os.path.exists(html_path))
            self.assertTrue(os.path.exists(json_path))


if __name__ == "__main__":
    unittest.main()
