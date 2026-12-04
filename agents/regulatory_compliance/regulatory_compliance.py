"""
Regulatory Compliance Agent - Autonomous multi-jurisdictional financial & crypto
compliance assessment, AML/KYC risk scoring, and report generation agent.
"""

from __future__ import annotations

import asyncio
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fin.base_agent import BaseAgent
from fin.data_integration import DataIntegrationManager
from fin.llm import LLMClient


class RegulatoryCompliance(BaseAgent):
    """
    Autonomous agent specializing in:
    1. Multi-jurisdictional crypto & fintech regulatory tracking (US, EU, UK, SG, IN, JP)
    2. Transaction-level AML/KYC/Travel Rule & cross-border compliance risk scoring
    3. Framework-aligned compliance report generation (ISO 27001, PCI-DSS, NIST, RBI)
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        name: str = "regulatory_compliance",
        description: str = "Tracks global financial & crypto regulations and assesses compliance risks",
        seed: Optional[str] = None,
        data_manager: Optional[DataIntegrationManager] = None,
        llm_client: Optional[LLMClient] = None,
    ):
        if isinstance(config, str):
            name = config
            config = None

        self.regulations: Dict[str, Dict[str, Any]] = {}
        self.jurisdictions: Dict[str, Dict[str, Any]] = {}
        self.compliance_frameworks: Dict[str, Dict[str, Any]] = {}
        self.last_updated = datetime.now(timezone.utc)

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
        self._load_regulatory_catalog()
        self._register_tools()

    def _load_regulatory_catalog(self) -> None:
        self.jurisdictions = {
            "us": {
                "name": "United States",
                "key_regulators": ["SEC", "CFTC", "FinCEN", "OCC", "FDIC"],
                "regulatory_approach": "multi-agency enforcement & rulemaking",
                "crypto_stance": "evolving",
                "compliance_complexity": "high",
            },
            "eu": {
                "name": "European Union",
                "key_regulators": ["ESMA", "EBA", "ECB", "National Competent Authorities"],
                "regulatory_approach": "harmonized statutory framework",
                "crypto_stance": "regulated (MiCA & DORA)",
                "compliance_complexity": "high",
            },
            "uk": {
                "name": "United Kingdom",
                "key_regulators": ["FCA", "PRA", "Bank of England"],
                "regulatory_approach": "principles-based",
                "crypto_stance": "regulated",
                "compliance_complexity": "medium",
            },
            "sg": {
                "name": "Singapore",
                "key_regulators": ["MAS"],
                "regulatory_approach": "centralized risk-based",
                "crypto_stance": "progressive & licensing-driven",
                "compliance_complexity": "medium",
            },
            "in": {
                "name": "India",
                "key_regulators": ["RBI", "SEBI", "FIU-IND", "IFSCA"],
                "regulatory_approach": "centralized strict oversight",
                "crypto_stance": "taxed & AML-regulated (PMLA/FIU-IND)",
                "compliance_complexity": "high",
            },
        }
        self.regulations = {
            "aml_kyc": {
                "name": "Anti-Money Laundering / Know Your Customer & FATF Travel Rule",
                "jurisdictions": ["global", "us", "eu", "uk", "sg", "in"],
                "key_requirements": ["Customer identification (CIP/CDD)", "Sanctions & PEP screening", "Travel Rule & SAR filing"],
                "penalties": "Severe civil/criminal penalties and license revocation",
                "compliance_priority": "critical",
            },
            "mica": {
                "name": "Markets in Crypto-Assets Regulation (MiCA)",
                "jurisdictions": ["eu"],
                "key_requirements": ["CASP authorization", "ART/EMT reserve & redemption backing", "Whitepaper & market abuse controls"],
                "penalties": "Up to 5-12.5% of annual turnover or €5M-€15M",
                "compliance_priority": "high",
            },
            "dora": {
                "name": "Digital Operational Resilience Act (DORA)",
                "jurisdictions": ["eu"],
                "key_requirements": ["ICT risk management", "Major incident reporting", "Third-party ICT vendor oversight"],
                "penalties": "Periodic penalty payments and supervisory sanctions",
                "compliance_priority": "high",
            },
            "gdpr": {
                "name": "General Data Protection Regulation (GDPR)",
                "jurisdictions": ["eu"],
                "key_requirements": ["Lawful basis & consent", "Data minimization", "Breach notification within 72h"],
                "penalties": "Up to 4% of global annual turnover or €20M",
                "compliance_priority": "high",
            },
            "sec_regulations": {
                "name": "US Federal Securities & Digital Asset Laws",
                "jurisdictions": ["us"],
                "key_requirements": ["Howey test token classification", "Registration or Reg D/S exemption", "Broker-dealer & custody rules"],
                "penalties": "Disgorgement, civil penalties, cease-and-desist orders",
                "compliance_priority": "high",
            },
            "pmla": {
                "name": "Prevention of Money Laundering Act (PMLA) - VDA Rules",
                "jurisdictions": ["in"],
                "key_requirements": ["FIU-IND registration", "KYC & STR reporting", "Designated Director & Principal Officer"],
                "penalties": "Substantial fines and imprisonment up to 7-10 years",
                "compliance_priority": "critical",
            },
            "dpdp": {
                "name": "Digital Personal Data Protection Act (DPDP)",
                "jurisdictions": ["in"],
                "key_requirements": ["Notice & verifiable consent", "Purpose limitation", "Data fiduciary breach reporting"],
                "penalties": "Up to INR 250 crore per serious breach",
                "compliance_priority": "high",
            },
        }
        self.compliance_frameworks = {
            "iso_27001": {
                "name": "ISO/IEC 27001 - Information Security",
                "focus": "Information security management system (ISMS)",
                "key_controls": ["Asset management", "Access control", "Cryptography", "Incident management"],
            },
            "pci_dss": {
                "name": "PCI-DSS v4.0",
                "focus": "Payment cardholder data security",
                "key_controls": ["Network segmentation", "Cardholder data encryption", "Vulnerability management"],
            },
            "nist": {
                "name": "NIST Cybersecurity Framework 2.0",
                "focus": "Enterprise cybersecurity risk governance",
                "key_controls": ["Govern", "Identify", "Protect", "Detect", "Respond", "Recover"],
            },
            "rbi_guidelines": {
                "name": "RBI Cybersecurity & Digital Lending Framework",
                "focus": "Indian financial institution security & governance",
                "key_controls": ["IT governance", "SOC continuous surveillance", "Data localization", "Incident response"],
            },
        }

    def _register_tools(self) -> None:
        self.register_tool(
            name="get_jurisdiction_regulations",
            description="Retrieve regulatory bodies, stance, and applicable laws for a jurisdiction code (us, eu, uk, sg, in).",
            parameters={
                "type": "object",
                "properties": {"jurisdiction": {"type": "string", "enum": ["us", "eu", "uk", "sg", "in"]}},
                "required": ["jurisdiction"],
            },
            func=self.get_jurisdiction_profile,
            tags=["compliance", "jurisdiction"],
        )
        self.register_tool(
            name="assess_transaction_compliance",
            description="Evaluate AML/KYC, Travel Rule, and cross-border compliance risk for a financial or crypto transaction.",
            parameters={
                "type": "object",
                "properties": {
                    "origin_jurisdiction": {"type": "string", "default": "us"},
                    "destination_jurisdiction": {"type": "string", "default": "eu"},
                    "asset_type": {"type": "string", "default": "cryptocurrency"},
                    "amount": {"type": "number", "default": 10000},
                    "party_type": {"type": "string", "default": "business"},
                },
            },
            func=self._assess_transaction_tool,
            tags=["compliance", "aml"],
        )
        self.register_tool(
            name="generate_compliance_report",
            description="Generate an actionable compliance checklist for a framework (iso_27001, pci_dss, nist, rbi_guidelines) and jurisdiction.",
            parameters={
                "type": "object",
                "properties": {
                    "framework": {"type": "string", "default": "iso_27001"},
                    "jurisdiction": {"type": "string", "default": "eu"},
                },
            },
            func=self._generate_report_tool,
            tags=["compliance", "report"],
        )

    def _assess_transaction_tool(
        self,
        origin_jurisdiction: str = "us",
        destination_jurisdiction: str = "eu",
        asset_type: str = "cryptocurrency",
        amount: float = 10000,
        party_type: str = "business",
    ) -> Dict[str, Any]:
        return self.assess_transaction_compliance(
            {
                "origin_jurisdiction": origin_jurisdiction,
                "destination_jurisdiction": destination_jurisdiction,
                "asset_type": asset_type,
                "amount": amount,
                "party_type": party_type,
            }
        )

    def _generate_report_tool(self, framework: str = "iso_27001", jurisdiction: str = "eu") -> Dict[str, Any]:
        return self.generate_compliance_report(framework, {"jurisdiction": jurisdiction})

    def get_jurisdiction_profile(self, jurisdiction: str) -> Dict[str, Any]:
        jcode = jurisdiction.lower()
        jdata = self.jurisdictions.get(jcode)
        if not jdata:
            return {"error": f"Unknown jurisdiction: {jurisdiction}"}
        regs = [
            {"code": k, "name": v["name"], "priority": v["compliance_priority"], "requirements": v["key_requirements"]}
            for k, v in self.regulations.items()
            if jcode in v["jurisdictions"] or "global" in v["jurisdictions"]
        ]
        return {"code": jcode, **jdata, "applicable_regulations": regs}

    async def _autonomous_execute(self, query: str, context: Dict[str, Any]) -> Dict[str, Any]:
        query_lower = query.lower()
        insights: List[str] = []
        recommendations: List[str] = []
        risks: List[Dict[str, str]] = []
        compliance_requirements: List[Dict[str, str]] = []
        reasoning_steps: List[str] = []

        # Word-boundary jurisdiction detection so 'in' does not falsely match 'fintech'
        j_patterns = {
            "us": r"\b(us|usa|united states|sec|fincen|cftc)\b",
            "eu": r"\b(eu|europe|european|mica|dora|gdpr|esma)\b",
            "uk": r"\b(uk|united kingdom|britain|fca)\b",
            "sg": r"\b(sg|singapore|mas)\b",
            "in": r"\b(india|indian|rbi|sebi|pmla|fiu-ind|dpdp)\b",
        }
        detected_j = [code for code, pat in j_patterns.items() if re.search(pat, query_lower)]
        if not detected_j:
            detected_j = ["eu", "us"]

        tasks = []
        for jcode in detected_j[:2]:
            reasoning_steps.append(f"Querying regulatory profile for jurisdiction `{jcode.upper()}`.")
            tasks.append(self.call_tool("get_jurisdiction_regulations", jurisdiction=jcode))

        if any(w in query_lower for w in ("transaction", "transfer", "cross-border", "aml", "kyc", "defi", "launch")):
            origin = detected_j[0]
            dest = detected_j[1] if len(detected_j) > 1 else ("us" if origin != "us" else "eu")
            reasoning_steps.append(f"Running AML/KYC transaction compliance risk assessment ({origin.upper()} -> {dest.upper()}).")
            tasks.append(
                self.call_tool(
                    "assess_transaction_compliance",
                    origin_jurisdiction=origin,
                    destination_jurisdiction=dest,
                    asset_type="cryptocurrency" if any(k in query_lower for k in ("crypto", "defi", "token", "blockchain", "eth")) else "fiat",
                    amount=25000,
                    party_type="business",
                )
            )

        records = await asyncio.gather(*tasks)

        for rec in records:
            if not rec.success or not isinstance(rec.result, dict):
                continue
            res = rec.result
            if rec.tool_name == "get_jurisdiction_regulations" and not res.get("error"):
                reg_names = [r["name"] for r in res["applicable_regulations"][:3]]
                insights.append(
                    f"{res['name']} ({', '.join(res['key_regulators'])}): {res['regulatory_approach']}; crypto stance is {res['crypto_stance']}. Key frameworks: {', '.join(reg_names)}."
                )
                for r in res["applicable_regulations"]:
                    for req in r["requirements"]:
                        compliance_requirements.append(
                            {"regulation": r["name"], "requirement": req, "priority": r["priority"]}
                        )
                recommendations.append(
                    f"Implement mandatory licensing, disclosure, and AML/KYC controls aligned with {res['name']} regulators ({', '.join(res['key_regulators'][:2])})."
                )
                if res["compliance_complexity"] == "high":
                    risks.append(
                        {
                            "category": "Regulatory",
                            "description": f"High multi-regime compliance complexity in {res['name']}.",
                            "severity": "High",
                            "mitigation": f"Engage specialized {res['name']} financial regulatory counsel prior to launch.",
                        }
                    )

            elif rec.tool_name == "assess_transaction_compliance":
                insights.append(
                    f"Cross-border compliance screening rated overall risk as {res['overall_risk'].upper()}; required controls: {', '.join(res['required_checks'][:4])}."
                )
                recommendations.extend(res.get("recommendations", [])[:2])

        confidence = min(0.92, 0.50 + 0.12 * len(insights) + 0.06 * len(records))
        return {
            "insights": insights,
            "recommendations": list(dict.fromkeys(recommendations)),
            "risks": risks,
            "compliance_requirements": compliance_requirements[:10],
            "confidence": round(confidence, 2),
            "mode": "tool_autonomous",
            "tool_calls": [r.to_dict() for r in records],
            "reasoning_steps": reasoning_steps,
        }

    def get_capabilities(self) -> List[str]:
        return [
            "Track financial and crypto regulations across US, EU, UK, Singapore, and India",
            "Score cross-border AML/KYC, Travel Rule, and digital-asset transaction risks",
            "Generate structured compliance reports for ISO 27001, PCI-DSS, NIST, and RBI frameworks",
            "Identify regulatory licensing, custody, and data-privacy obligations",
        ]

    def assess_transaction_compliance(self, transaction_details: Dict[str, Any]) -> Dict[str, Any]:
        origin = str(transaction_details.get("origin_jurisdiction", "unknown")).lower()
        dest = str(transaction_details.get("destination_jurisdiction", "unknown")).lower()
        asset_type = str(transaction_details.get("asset_type", "unknown")).lower()
        amount = float(transaction_details.get("amount", 0))
        party_type = str(transaction_details.get("party_type", "individual")).lower()
        is_cross_border = origin != dest

        risk_level = "low"
        risk_factors: List[str] = []
        required_checks: List[str] = ["AML/KYC verification", "Sanctions & PEP screening"]

        if origin in ("sanctioned", "high-risk") or dest in ("sanctioned", "high-risk"):
            risk_level = "high"
            risk_factors.append(f"High-risk or sanctioned jurisdiction involved ({origin} -> {dest})")

        if is_cross_border:
            required_checks.append("Cross-border transfer & FATF Travel Rule reporting")
            if risk_level != "high":
                risk_level = "medium"
            risk_factors.append("Cross-border corridor requires dual-jurisdiction compliance")

        if asset_type in ("cryptocurrency", "crypto", "digital asset", "token"):
            if risk_level != "high":
                risk_level = "medium"
            risk_factors.append("Digital asset transfer requires on-chain provenance screening")
            required_checks.extend(["On-chain wallet risk screening", "Source-of-funds verification"])

        if (asset_type == "fiat" and amount >= 10000) or (
            asset_type in ("cryptocurrency", "crypto", "digital asset", "token") and amount >= 3000
        ):
            required_checks.append("Large transaction / Travel Rule threshold reporting")
            if risk_level == "low":
                risk_level = "medium"
            risk_factors.append(f"Transaction amount (${amount:,.2f}) exceeds regulatory reporting threshold")

        if party_type in ("business", "corporation", "entity"):
            required_checks.append("Ultimate Beneficial Ownership (UBO) verification")

        jurisdictional_requirements = []
        for jcode in {origin, dest}:
            if jcode in self.jurisdictions:
                jdata = self.jurisdictions[jcode]
                jurisdictional_requirements.append(
                    f"{jdata['name']}: Comply with {', '.join(jdata['key_regulators'])} mandates"
                )

        if risk_level == "high":
            recs = [
                "Conduct Enhanced Due Diligence (EDD) and obtain senior compliance sign-off",
                "Evaluate Suspicious Activity Report (SAR) filing obligations",
            ]
        elif risk_level == "medium":
            recs = [
                "Verify source of funds and attach Travel Rule originator/beneficiary metadata",
                "Screen counterparty wallet addresses against sanctions and mixer heuristics",
            ]
        else:
            recs = ["Process under standard CDD procedures and retain audit trail for 5+ years"]

        return {
            "overall_risk": risk_level,
            "risk_factors": risk_factors,
            "required_checks": list(dict.fromkeys(required_checks)),
            "jurisdictional_requirements": jurisdictional_requirements,
            "recommendations": recs,
        }

    def generate_compliance_report(self, framework: str, scope: Dict[str, Any]) -> Dict[str, Any]:
        framework_data = self.compliance_frameworks.get(framework)
        if not framework_data:
            return {
                "error": f"Framework {framework} not found",
                "recommendations": ["Select from: " + ", ".join(self.compliance_frameworks.keys())],
            }

        jurisdiction = str(scope.get("jurisdiction", "global")).lower()
        applicable_regulations = [
            {
                "code": rcode,
                "name": rdata["name"],
                "priority": rdata["compliance_priority"],
                "key_requirements": rdata["key_requirements"],
            }
            for rcode, rdata in self.regulations.items()
            if jurisdiction in rdata["jurisdictions"] or "global" in rdata["jurisdictions"]
        ]

        compliance_actions = []
        for reg in applicable_regulations:
            for req in reg["key_requirements"]:
                compliance_actions.append(
                    {
                        "regulation": reg["name"],
                        "requirement": req,
                        "priority": reg["priority"],
                        "action": f"Implement verifiable controls for {req}",
                    }
                )
        for ctrl in framework_data["key_controls"]:
            compliance_actions.append(
                {
                    "regulation": framework_data["name"],
                    "requirement": ctrl,
                    "priority": "high",
                    "action": f"Implement {ctrl} aligned with {framework_data['name']}",
                }
            )

        return {
            "framework": {"code": framework, "name": framework_data["name"], "focus": framework_data["focus"]},
            "scope": {
                "jurisdiction": jurisdiction,
                "business_activities": scope.get("business_activities", []),
                "product_types": scope.get("product_types", []),
            },
            "applicable_regulations": applicable_regulations,
            "key_controls": framework_data["key_controls"],
            "compliance_actions": compliance_actions,
            "recommendations": [
                "Prioritize critical AML/KYC and licensing controls before commercial launch",
                f"Schedule independent audits against {framework_data['name']} controls",
            ],
        }
