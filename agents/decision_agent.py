"""LLM Decision Agent - Final Eligibility Decisions"""

from typing import Dict, Any, List, Optional
from dataclasses import dataclass
import json
from utils.logging_config import get_logger

logger = get_logger(__name__)

# Try importing LangChain - might not be installed yet
try:
    from langchain_community.llms import Ollama
    from langchain.prompts import PromptTemplate
    from langchain.chains import LLMChain
    LANGCHAIN_AVAILABLE = True
except ImportError:
    logger.warning("LangChain not available. Run: pip install langchain langchain-community")
    LANGCHAIN_AVAILABLE = False


# ==============================================================================
# Data structures for decisions and support allocation
# ==============================================================================

@dataclass
class SupportAllocation:
    """Support package allocated to applicant."""
    financial_support: Dict[str, Any]
    economic_enablement: Dict[str, Any]
    total_monthly_value: float
    duration_months: int
    conditions: List[str]


@dataclass
class FinalDecision:
    """Final decision from LLM agent."""
    applicant_id: str
    final_decision: str  # "APPROVE", "DECLINE", "ESCALATE"
    confidence: float
    reasoning_steps: List[str]
    decision_rationale: str
    support_allocation: Optional[SupportAllocation]
    recommendations: List[str]
    language: str


# ============================================================================
# ReAct DECISION AGENT
# ============================================================================

class ReactDecisionAgent:
    """
    LLM agent using ReAct framework for final eligibility decisions.
    
    ReAct PROCESS:
    1. Thought: Agent reasons about the case
    2. Action: Might request additional info or analysis
    3. Observation: Receives information
    4. ... (repeat until ready to decide)
    5. Final Decision: With detailed rationale
    
    INPUTS:
    - Applicant profile (extracted + normalized data)
    - ML prediction (probability + features)
    - Validation results (data quality, conflicts)
    
    OUTPUT:
    - Final decision (approve/decline/escalate)
    - Detailed reasoning trace
    - Support allocation if approved
    """
    
    # The prompt template we use for the LLM
    REACT_PROMPT_TEMPLATE = """You are an AI assistant helping evaluate social support applications.

You need to make a decision based on:
1. The applicant's profile
2. What our ML model predicted
3. Data quality checks

Think through it step-by-step using ReAct reasoning.

=== APPLICANT PROFILE ===
Name: {applicant_name}
Age: {age} years
Family Size: {family_size} members
Monthly Income: {monthly_income} AED
Employment Status: {employment_status}
Housing Status: {housing_status}
Credit Score: {credit_score}

=== ML MODEL PREDICTION ===
Decision: {ml_decision}
Probability: {ml_probability:.1%}
Top Risk Factors: {risk_factors}
Top Support Factors: {support_factors}

=== DATA QUALITY ===
Quality Score: {data_quality_score:.1%}
Validation Errors: {validation_errors}
Validation Warnings: {validation_warnings}

=== YOUR TASK ===
Make a final decision: APPROVE, DECLINE, or ESCALATE (for human review)

Follow this ReAct reasoning process:

Thought 1: [Assess the applicant's basic situation]
Thought 2: [Evaluate the ML model's recommendation]
Thought 3: [Consider data quality and any concerns]
Thought 4: [Think about fairness and edge cases]
Thought 5: [Consider policy guidelines]
Final Decision: [APPROVE/DECLINE/ESCALATE]

Provide your response in this exact JSON format:
{{
    "reasoning_steps": [
        "Step 1: ...",
        "Step 2: ...",
        ...
    ],
    "final_decision": "APPROVE or DECLINE or ESCALATE",
    "confidence": 0.85,
    "decision_rationale": "Clear explanation of why this decision was made",
    "support_allocation": {{
        "financial_support": {{
            "cash_transfer_monthly": 1500,
            "utilities_subsidy": 300,
            "food_vouchers": 500
        }},
        "economic_enablement": {{
            "skills_training": "Digital literacy program",
            "job_matching": true,
            "career_counseling": true
        }},
        "total_monthly_value": 2300,
        "duration_months": 6
    }},
    "recommendations": [
        "Recommendation 1",
        "Recommendation 2"
    ]
}}

Begin your reasoning:"""

    def __init__(
        self,
        model_name: str = "qwen2:1.5b",
        base_url: str = "http://localhost:11434",
        language: str = "en"
    ):
        """
        Initialize ReAct agent.
        
        Args:
            model_name: Ollama model name (qwen2:1.5b is lightweight)
            base_url: Ollama server URL
            language: "en" or "ar"
        """
        self.model_name = model_name
        self.base_url = base_url
        self.language = language
        self.llm = None
        self.chain = None
        
        if LANGCHAIN_AVAILABLE:
            try:
                self._initialize_llm()
            except Exception as e:
                logger.warning(f"Failed to initialize LLM: {e}. Using fallback.")
                self.llm = None
    
    def _initialize_llm(self):
        """Initialize Ollama LLM and chain."""
        logger.info(f"Initializing Ollama with model: {self.model_name}")
        
        self.llm = Ollama(
            model=self.model_name,
            base_url=self.base_url,
            temperature=0.3,  # Low temperature for consistent decisions
            num_predict=2000,  # Max tokens
        )
        
        # Create prompt template
        prompt = PromptTemplate(
            template=self.REACT_PROMPT_TEMPLATE,
            input_variables=[
                "applicant_name", "age", "family_size", "monthly_income",
                "employment_status", "housing_status", "credit_score",
                "ml_decision", "ml_probability", "risk_factors", "support_factors",
                "data_quality_score", "validation_errors", "validation_warnings"
            ]
        )
        
        # Create chain
        self.chain = LLMChain(llm=self.llm, prompt=prompt)
        
        logger.info("LLM initialized successfully")
    
    def decide(
        self,
        applicant_data: Dict[str, Any],
        ml_result: Any,
        validation_result: Optional[Dict[str, Any]] = None
    ) -> FinalDecision:
        """
        Make final decision using ReAct reasoning.
        
        Args:
            applicant_data: Normalized applicant data
            ml_result: EligibilityResult from ML classifier
            validation_result: Validation results (optional)
        
        Returns:
            FinalDecision with reasoning and support allocation
        """
        logger.info("LLM Agent making final decision...")
        
        # If LLM not available, use rule-based fallback
        if not self.llm:
            return self._fallback_decision(applicant_data, ml_result, validation_result)
        
        try:
            # Prepare input for LLM
            prompt_vars = self._prepare_prompt_vars(applicant_data, ml_result, validation_result)
            
            # Run LLM chain
            response = self.chain.run(**prompt_vars)
            
            # Parse JSON response
            decision_data = self._parse_llm_response(response)
            
            # Create FinalDecision object
            support_alloc = None
            if decision_data["final_decision"] == "APPROVE" and "support_allocation" in decision_data:
                support_alloc = SupportAllocation(
                    financial_support=decision_data["support_allocation"].get("financial_support", {}),
                    economic_enablement=decision_data["support_allocation"].get("economic_enablement", {}),
                    total_monthly_value=decision_data["support_allocation"].get("total_monthly_value", 0),
                    duration_months=decision_data["support_allocation"].get("duration_months", 6),
                    conditions=decision_data["support_allocation"].get("conditions", [])
                )
            
            final_decision = FinalDecision(
                applicant_id=applicant_data.get("applicant_id", "unknown"),
                final_decision=decision_data["final_decision"],
                confidence=decision_data.get("confidence", 0.7),
                reasoning_steps=decision_data.get("reasoning_steps", []),
                decision_rationale=decision_data.get("decision_rationale", ""),
                support_allocation=support_alloc,
                recommendations=decision_data.get("recommendations", []),
                language=self.language
            )
            
            logger.info(f"LLM made decision: {final_decision.final_decision} (confidence: {final_decision.confidence:.1%})")
            # print(f"DEBUG: reasoning steps: {final_decision.reasoning_steps}")  # uncomment for debugging
            
            return final_decision
            
        except Exception as e:
            logger.error(f"LLM decision failed: {e}. Falling back to rule-based.")
            return self._fallback_decision(applicant_data, ml_result, validation_result)
    
    def _prepare_prompt_vars(
        self,
        applicant_data: Dict[str, Any],
        ml_result: Any,
        validation_result: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Prepare variables for prompt template."""
        # Extract applicant info
        name = (
            applicant_data.get("applicant_name") or
            applicant_data.get("name_english") or
            applicant_data.get("name") or
            "Applicant"
        )
        
        return {
            "applicant_name": name,
            "age": applicant_data.get("age", "N/A"),
            "family_size": applicant_data.get("family_size", "N/A"),
            "monthly_income": applicant_data.get("monthly_income") or applicant_data.get("current_income", 0),
            "employment_status": applicant_data.get("employment_status", "N/A"),
            "housing_status": applicant_data.get("housing_status", "N/A"),
            "credit_score": applicant_data.get("credit_score", "N/A"),
            "ml_decision": ml_result.decision,
            "ml_probability": ml_result.probability_eligible,
            "risk_factors": ", ".join(ml_result.risk_factors[:3]) if ml_result.risk_factors else "None",
            "support_factors": ", ".join(ml_result.support_factors[:3]) if ml_result.support_factors else "None",
            "data_quality_score": applicant_data.get("data_quality_score", 1.0),
            "validation_errors": len(validation_result.get("validation_errors", [])) if validation_result else 0,
            "validation_warnings": len(validation_result.get("validation_warnings", [])) if validation_result else 0
        }
    
    def _parse_llm_response(self, response: str) -> Dict[str, Any]:
        """
        Parse LLM JSON response.
        
        LLMs sometimes return malformed JSON, so we try to extract it.
        """
        # Try to find JSON in response
        try:
            # Look for {...} pattern
            start = response.find("{")
            end = response.rfind("}") + 1
            if start >= 0 and end > start:
                json_str = response[start:end]
                return json.loads(json_str)
            else:
                raise ValueError("No JSON found in response")
        except Exception as e:
            logger.warning(f"Failed to parse LLM response as JSON: {e}")
            # Return minimal structure
            return {
                "final_decision": "ESCALATE",
                "confidence": 0.5,
                "reasoning_steps": ["Unable to parse LLM response"],
                "decision_rationale": "System error - requires human review",
                "recommendations": ["Manual review recommended"]
            }
    
    def _fallback_decision(
        self,
        applicant_data: Dict[str, Any],
        ml_result: Any,
        validation_result: Optional[Dict[str, Any]]
    ) -> FinalDecision:
        """
        Fallback rule-based decision when LLM unavailable.
        
        Uses simple heuristics to make decision.
        """
        logger.info("Using rule-based fallback decision")
        
        # Trust ML decision if high quality data
        data_quality = applicant_data.get("data_quality_score", 0.9)
        
        if data_quality >= 0.8:
            # High quality data - trust ML
            if ml_result.decision == "APPROVE":
                final_decision = "APPROVE"
                confidence = ml_result.probability_eligible
            elif ml_result.decision == "SOFT_DECLINE":
                final_decision = "DECLINE"
                confidence = 1.0 - ml_result.probability_eligible
            else:
                final_decision = "ESCALATE"
                confidence = 0.6
        else:
            # Low quality data - escalate
            final_decision = "ESCALATE"
            confidence = 0.5
        
        # Simple support allocation
        support_alloc = None
        if final_decision == "APPROVE":
            income = applicant_data.get("monthly_income") or applicant_data.get("current_income", 0)
            family_size = applicant_data.get("family_size", 1)
            
            # Calculate basic support
            cash_transfer = max(1000, min(3000, (2500 - income) * 0.7))
            
            support_alloc = SupportAllocation(
                financial_support={
                    "cash_transfer_monthly": round(cash_transfer, 0),
                    "utilities_subsidy": 300,
                    "food_vouchers": 500
                },
                economic_enablement={
                    "skills_training": "Digital literacy program",
                    "job_matching": True,
                    "career_counseling": True
                },
                total_monthly_value=round(cash_transfer + 800, 0),
                duration_months=6,
                conditions=["Active job search", "Monthly check-ins"]
            )
        
        return FinalDecision(
            applicant_id=applicant_data.get("applicant_id", "unknown"),
            final_decision=final_decision,
            confidence=confidence,
            reasoning_steps=[
                "Evaluated data quality",
                f"ML recommendation: {ml_result.decision}",
                f"Data quality: {data_quality:.1%}",
                "Applied decision rules"
            ],
            decision_rationale=f"Rule-based decision. ML suggests {ml_result.decision}. Data quality: {data_quality:.1%}.",
            support_allocation=support_alloc,
            recommendations=["Consider additional documentation", "Review in 3 months"],
            language=self.language
        )


# ============================================================================
# SUPPORT ALLOCATION CALCULATOR
# ============================================================================

class SupportAllocator:
    """
    Calculates appropriate support packages based on need.
    
    SUPPORT TYPES:
    1. Financial Support:
       - Direct cash transfers
       - Utilities subsidy
       - Food vouchers
       - Housing assistance
    
    2. Economic Enablement:
       - Skills training programs
       - Job matching services
       - Career counseling
       - Microfinance access
    """
    
    def calculate_support(
        self,
        applicant_data: Dict[str, Any],
        decision: str
    ) -> Optional[SupportAllocation]:
        """
        Calculate support package based on applicant needs.
        
        Args:
            applicant_data: Applicant profile
            decision: Final decision (only APPROVE gets support)
        
        Returns:
            SupportAllocation or None
        """
        if decision != "APPROVE":
            return None
        
        income = applicant_data.get("monthly_income") or applicant_data.get("current_income", 0)
        family_size = applicant_data.get("family_size", 1)
        employment_status = applicant_data.get("employment_status", "").lower()
        housing_status = applicant_data.get("housing_status", "").lower()
        has_skills = applicant_data.get("has_technical_skills", False)
        
        # Calculate income gap
        poverty_line = 2500.0
        needed_income = poverty_line * (1 + (family_size - 1) * 0.4)
        income_gap = max(0, needed_income - income)
        
        # Financial support components
        cash_transfer = min(3000, income_gap * 0.7)  # Cover 70% of gap, max 3000
        
        utilities_subsidy = 200 if family_size <= 3 else 400
        food_vouchers = 300 * min(family_size, 6)  # 300 per person, max 6
        
        housing_assistance = 0
        if housing_status == "rented":
            housing_assistance = min(1000, applicant_data.get("monthly_rent", 0) * 0.3)
        
        # Economic enablement
        enablement = {
            "skills_training": None,
            "job_matching": False,
            "career_counseling": False,
            "microfinance_access": False
        }
        
        if employment_status in ["unemployed", "self_employed"]:
            enablement["job_matching"] = True
            enablement["career_counseling"] = True
            
            if has_skills:
                enablement["skills_training"] = "Advanced technical training"
            else:
                enablement["skills_training"] = "Basic digital literacy + vocational training"
        
        if employment_status == "self_employed":
            enablement["microfinance_access"] = True
        
        total_financial = cash_transfer + utilities_subsidy + food_vouchers + housing_assistance
        
        # Duration based on situation severity
        if income < 1000 or employment_status == "unemployed":
            duration = 12  # months
        else:
            duration = 6
        
        return SupportAllocation(
            financial_support={
                "cash_transfer_monthly": round(cash_transfer, 0),
                "utilities_subsidy": round(utilities_subsidy, 0),
                "food_vouchers": round(food_vouchers, 0),
                "housing_assistance": round(housing_assistance, 0)
            },
            economic_enablement=enablement,
            total_monthly_value=round(total_financial, 0),
            duration_months=duration,
            conditions=[
                "Active job search (if unemployed)",
                "Attend skills training (if enrolled)",
                "Monthly progress check-ins",
                "Update income information quarterly"
            ]
        )


# ============================================================================
# GLOBAL INSTANCES
# ============================================================================

decision_agent = ReactDecisionAgent()
support_allocator = SupportAllocator()


if __name__ == "__main__":
    """Demo: Test decision agent."""
    print("🧪 Testing ReAct Decision Agent\n")
    
    # Mock applicant data
    from ml.classifiers import EligibilityResult
    
    applicant = {
        "applicant_id": "APP-00001",
        "applicant_name": "Ahmed Al-Mansouri",
        "age": 45,
        "family_size": 5,
        "monthly_income": 3200,
        "employment_status": "unemployed",
        "housing_status": "rented",
        "credit_score": 650,
        "data_quality_score": 0.92
    }
    
    ml_result = EligibilityResult(
        applicant_id="APP-00001",
        probability_eligible=0.75,
        decision="APPROVE",
        rationale="Family of 5 with low income qualifies",
        feature_importance={},
        risk_factors=["High rent burden"],
        support_factors=["Large family", "Low income per person"]
    )
    
    # Make decision
    agent = ReactDecisionAgent()
    decision = agent.decide(applicant, ml_result)
    
    print(f"Final Decision: {decision.final_decision}")
    print(f"   Confidence: {decision.confidence:.1%}")
    print(f"   Rationale: {decision.decision_rationale}")
    
    if decision.support_allocation:
        print(f"\nSupport Package:")
        print(f"   Monthly Value: {decision.support_allocation.total_monthly_value} AED")
        print(f"   Duration: {decision.support_allocation.duration_months} months")
        print(f"   Financial: {decision.support_allocation.financial_support}")
        print(f"   Enablement: {decision.support_allocation.economic_enablement}")
