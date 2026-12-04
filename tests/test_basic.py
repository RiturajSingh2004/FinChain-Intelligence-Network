"""
Basic tests for the FinChain Intelligence Network components.
"""

import unittest

from agents.blockchain_analyst.blockchain_analyst import BlockchainAnalyst
from agents.ml_investment_strategist.ml_investment_strategist import MLInvestmentStrategist
from fin.data_integration import DataIntegrationManager
from fin.llm import LLMClient
from fin.orchestrator import FinChainOrchestrator


class TestFinChainComponents(unittest.TestCase):
    """Test cases for core FinChain Intelligence Network components."""

    def setUp(self):
        dm = DataIntegrationManager({"offline_mode": True})
        llm = LLMClient({"disable_llm": True})
        self.blockchain_analyst = BlockchainAnalyst(data_manager=dm, llm_client=llm)
        self.ml_investment_strategist = MLInvestmentStrategist(data_manager=dm, llm_client=llm)
        self.orchestrator = FinChainOrchestrator(llm_client=llm)
        self.orchestrator.register_agent(self.blockchain_analyst)
        self.orchestrator.register_agent(self.ml_investment_strategist)

    def test_blockchain_analyst(self):
        capabilities = self.blockchain_analyst.get_capabilities()
        self.assertGreater(len(capabilities), 0)

        response = self.blockchain_analyst.process_query("Analyze smart contract risks in DeFi protocols")
        self.assertIn("insights", response)
        self.assertIn("recommendations", response)
        self.assertIn("confidence", response)
        self.assertIn("tool_calls", response)
        self.assertGreater(len(response["tool_calls"]), 0)

        health = self.blockchain_analyst.health_check()
        self.assertEqual(health["status"], "healthy")

    def test_ml_investment_strategist(self):
        capabilities = self.ml_investment_strategist.get_capabilities()
        self.assertGreater(len(capabilities), 0)

        response = self.ml_investment_strategist.process_query(
            "Recommend investment strategy for an aggressive investor"
        )
        self.assertIn("insights", response)
        self.assertIn("recommendations", response)
        self.assertIn("portfolio_allocation", response)
        self.assertAlmostEqual(sum(response["portfolio_allocation"].values()), 100.0, places=1)

        analysis = self.ml_investment_strategist.analyze_asset("BTC", "short")
        self.assertEqual(analysis["asset"], "BTC")
        self.assertIn("recommendation", analysis)

    def test_orchestrator(self):
        registered_agents = self.orchestrator.get_registered_agents()
        self.assertEqual(len(registered_agents), 2)
        self.assertIn("blockchain_analyst", registered_agents)
        self.assertIn("ml_investment_strategist", registered_agents)

        response1 = self.orchestrator.process_query("Analyze smart contract security")
        self.assertIn("blockchain_analyst", response1["agents_consulted"])
        self.assertTrue(response1["executive_summary"])

        response2 = self.orchestrator.process_query("Optimize my investment portfolio")
        self.assertIn("ml_investment_strategist", response2["agents_consulted"])
        self.assertIsNotNone(response2["portfolio_allocation"])

        health = self.orchestrator.health_check()
        self.assertEqual(health["orchestrator"]["status"], "healthy")
        self.assertEqual(health["orchestrator"]["agent_count"], 2)


if __name__ == "__main__":
    unittest.main()
