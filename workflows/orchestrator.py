"""Workflow Orchestration using LangGraph"""

from typing import Dict, Any, TypedDict, Annotated, List
from dataclasses import asdict
import operator
from datetime import datetime
from utils.logging_config import get_logger

logger = get_logger(__name__)

# Try importing LangGraph - gracefully handle if not installed
try:
    from langgraph.graph import StateGraph, END
    from langgraph.checkpoint.memory import MemorySaver
    LANGGRAPH_AVAILABLE = True
except ImportError:
    logger.warning("LangGraph not installed. Run: pip install langgraph")
    LANGGRAPH_AVAILABLE = False

# Import our components
from data.extractors import multimodal_extractor
from data.normalizers import normalizer
from ml.classifiers import classifier
from agents.decision_agent import decision_agent, support_allocator

# State definition - this gets passed between all agents

class WorkflowState(TypedDict):
    """The state object that flows through the workflow pipeline."""
    applicant_id: str
    raw_data: Dict[str, Any]
    document_sources: List[str]
    normalized_data: Dict[str, Any]
    validation_results: Dict[str, Any]
    ml_prediction: Dict[str, Any]
    llm_decision: Dict[str, Any]
    support_allocation: Dict[str, Any]
    workflow_messages: Annotated[List[str], operator.add]
    errors: Annotated[List[str], operator.add]
    current_stage: str
    final_decision: str
    decision_confidence: float
    processing_complete: bool


# AGENT NODES

def data_extractor_agent(state: WorkflowState) -> WorkflowState:
    """Agent 1: Data Extraction"""
    logger.info("Starting Agent 1: Data Extraction")
    
    try:
        # If we already have the data (like from a test case), skip extraction
        if state.get("raw_data"):
            logger.info("Data already provided, skipping extraction")
            state["workflow_messages"].append("Using provided data")
            state["current_stage"] = "extraction_complete"
            return state

        sources = state.get("document_sources", [])
        if not sources:
            sources = [f"docs/{state['applicant_id']}_docs"]
        
        extraction_result = multimodal_extractor.extract_from_multiple_sources(sources, aggregate=True)
        state["raw_data"] = extraction_result["data"]
        state["workflow_messages"].append(f"Data extracted (confidence: {extraction_result['confidence']:.1%})")
        state["current_stage"] = "extraction_complete"
    except Exception as e:
        logger.error(f"Extraction failed: {e}")
        state["errors"].append(str(e))
        # Only set empty if there was no existing data
        if not state.get("raw_data"):
            state["raw_data"] = {}
    
    return state


def validation_agent(state: WorkflowState) -> WorkflowState:
    """Agent 2: Data Validation and Normalization"""
    logger.info("Starting Agent 2: Validation")
    
    try:
        raw_data = state.get("raw_data", {})
        data_sources = [{"data": raw_data, "metadata": {}, "confidence": 0.9}]
        normalized = normalizer.normalize(data_sources=data_sources)
        
        state["normalized_data"] = normalized
        state["validation_results"] = {
            "is_valid": normalized.get("is_valid", False),
            "quality_score": normalized.get("data_quality_score", 0.0),
            "errors": normalized.get("validation_errors", []),
            "warnings": normalized.get("validation_warnings", [])
        }
        state["workflow_messages"].append(f"Validated (quality: {normalized.get('data_quality_score', 0):.1%})")
        state["current_stage"] = "validation_complete"
    except Exception as e:
        logger.error(f"Validation failed: {e}")
        state["errors"].append(str(e))
        state["normalized_data"] = state.get("raw_data", {})
    
    return state


def ml_scoring_agent(state: WorkflowState) -> WorkflowState:
    """Agent 3: ML Scoring"""
    logger.info("AGENT 3: ML Scoring")
    
    try:
        normalized_data = state.get("normalized_data", {})
        ml_result = classifier.predict(normalized_data)
        
        state["ml_prediction"] = {
            "decision": ml_result.decision,
            "probability_eligible": ml_result.probability_eligible,
            "rationale": ml_result.rationale,
            "feature_importance": dict(list(ml_result.feature_importance.items())[:5]),
            "risk_factors": ml_result.risk_factors,
            "support_factors": ml_result.support_factors
        }
        state["workflow_messages"].append(f"ML Score: {ml_result.probability_eligible:.1%} -> {ml_result.decision}")
        state["current_stage"] = "ml_complete"
    except Exception as e:
        logger.error(f"ML scoring failed: {e}")
        state["errors"].append(str(e))
        state["ml_prediction"] = {"decision": "MANUAL_REVIEW", "probability_eligible": 0.5}
    
    return state


def llm_decision_agent_node(state: WorkflowState) -> WorkflowState:
    """Agent 4: LLM Decision"""
    logger.info("AGENT 4: LLM Decision")
    
    try:
        from ml.classifiers import EligibilityResult
        
        ml_pred = state.get("ml_prediction", {})
        ml_result = EligibilityResult(
            applicant_id=state["applicant_id"],
            probability_eligible=ml_pred.get("probability_eligible", 0.5),
            decision=ml_pred.get("decision", "MANUAL_REVIEW"),
            rationale=ml_pred.get("rationale", ""),
            feature_importance=ml_pred.get("feature_importance", {}),
            risk_factors=ml_pred.get("risk_factors", []),
            support_factors=ml_pred.get("support_factors", [])
        )
        
        llm_decision = decision_agent.decide(
            applicant_data=state.get("normalized_data", {}),
            ml_result=ml_result,
            validation_result=state.get("validation_results", {})
        )
        
        state["llm_decision"] = {
            "final_decision": llm_decision.final_decision,
            "confidence": llm_decision.confidence,
            "reasoning_steps": llm_decision.reasoning_steps,
            "decision_rationale": llm_decision.decision_rationale,
            "recommendations": llm_decision.recommendations
        }
        state["final_decision"] = llm_decision.final_decision
        state["decision_confidence"] = llm_decision.confidence
        
        if llm_decision.support_allocation:
            state["support_allocation"] = asdict(llm_decision.support_allocation)
        
        state["workflow_messages"].append(f"Final: {llm_decision.final_decision} ({llm_decision.confidence:.1%})")
        state["current_stage"] = "decision_complete"
    except Exception as e:
        logger.error(f"LLM decision failed: {e}")
        state["errors"].append(str(e))
        # Set fallback values
        state["final_decision"] = ml_pred.get("decision", "MANUAL_REVIEW")
        state["decision_confidence"] = ml_pred.get("probability_eligible", 0.5)
        state["llm_decision"] = {
            "final_decision": ml_pred.get("decision", "MANUAL_REVIEW"),
            "confidence": ml_pred.get("probability_eligible", 0.5),
            "reasoning_steps": ["LLM unavailable - using ML prediction"],
            "decision_rationale": f"Using ML model prediction: {ml_pred.get('rationale', 'N/A')}",
            "recommendations": []
        }
    
    return state


def support_allocation_agent_node(state: WorkflowState) -> WorkflowState:
    """Agent 5: Support Allocation"""
    logger.info("AGENT 5: Support Allocation")
    
    if state.get("final_decision") != "APPROVE":
        state["processing_complete"] = True
        return state
    
    if state.get("support_allocation"):
        state["processing_complete"] = True
        return state
    
    try:
        support = support_allocator.calculate_support(
            applicant_data=state.get("normalized_data", {}),
            decision=state["final_decision"]
        )
        if support:
            state["support_allocation"] = asdict(support)
            state["workflow_messages"].append(f"Support: {support.total_monthly_value} AED/month")
    except Exception as e:
        logger.error(f"Support allocation failed: {e}")
        state["errors"].append(str(e))
    
    state["processing_complete"] = True
    return state

# WORKFLOW GRAPH

def should_escalate(state: WorkflowState) -> str:
    """Routing logic"""
    quality_score = state.get("validation_results", {}).get("quality_score", 1.0)
    if quality_score < 0.6 or len(state.get("errors", [])) >= 3:
        state["final_decision"] = "ESCALATE"
        return "escalate"
    return "continue"


def create_workflow_graph():
    """Construct LangGraph workflow"""
    if not LANGGRAPH_AVAILABLE:
        raise ImportError("LangGraph not available")
    
    workflow = StateGraph(WorkflowState)
    
    workflow.add_node("data_extraction", data_extractor_agent)
    workflow.add_node("validation", validation_agent)
    workflow.add_node("ml_scoring", ml_scoring_agent)
    workflow.add_node("llm_decision", llm_decision_agent_node)
    workflow.add_node("support_allocation", support_allocation_agent_node)
    
    workflow.add_edge("data_extraction", "validation")
    workflow.add_conditional_edges("validation", should_escalate, {"continue": "ml_scoring", "escalate": END})
    workflow.add_edge("ml_scoring", "llm_decision")
    workflow.add_edge("llm_decision", "support_allocation")
    workflow.add_edge("support_allocation", END)
    
    workflow.set_entry_point("data_extraction")
    
    memory = MemorySaver()
    app = workflow.compile(checkpointer=memory)
    
    logger.info("Workflow graph compiled")
    return app


def run_workflow(applicant_id: str, document_sources: List[str] = None, applicant_data: Dict[str, Any] = None) -> Dict[str, Any]:
    """Execute multi-agent workflow"""
    logger.info(f"Starting workflow for: {applicant_id}")
    
    try:
        app = create_workflow_graph()
        
        initial_state = WorkflowState(
            applicant_id=applicant_id,
            raw_data=applicant_data or {},
            document_sources=document_sources or [],
            normalized_data={},
            validation_results={},
            ml_prediction={},
            llm_decision={},
            support_allocation={},
            workflow_messages=[],
            errors=[],
            current_stage="initialized",
            final_decision="",
            decision_confidence=0.0,
            processing_complete=False
        )
        
        config = {"configurable": {"thread_id": applicant_id}}
        final_state = app.invoke(initial_state, config=config)
        
        logger.info("Workflow complete")
        return final_state
        
    except Exception as e:
        logger.error(f"Workflow failed: {e}")
        return {"applicant_id": applicant_id, "final_decision": "ERROR", "errors": [str(e)]}

# LEGACY SUPPORT

def process_application(applicant_data: Dict[str, Any] = None) -> Dict[str, Any]:
    """Legacy function - runs workflow"""
    if applicant_data and "applicant_id" in applicant_data:
        return run_workflow(applicant_data["applicant_id"])
    else:
        return run_workflow("APP-DEMO-001")


if __name__ == "__main__":
    print("🧪 Testing Multi-Agent Workflow\n")
    result = run_workflow(applicant_id="APP-00001")
    
    print(f"\nResult: {result['final_decision']} ({result.get('decision_confidence', 0):.1%})")
    for msg in result.get('workflow_messages', []):
        print(f"  {msg}")
