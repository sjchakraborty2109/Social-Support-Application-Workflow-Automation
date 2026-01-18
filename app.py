"""Streamlit Web UI for Social Support Workflow"""

import streamlit as st
import json
from pathlib import Path
import time
from datetime import datetime
from workflows.orchestrator import run_workflow
from utils.synthetic_data import SyntheticDataGenerator, asdict
from config.settings import settings

# Page config
st.set_page_config(
    page_title="Social Support AI Workflow",
    page_icon="AI",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for the UI
st.markdown("""
    <style>
        .main-header {
            font-size: 2.5rem;
            font-weight: bold;
            color: #1f77b4;
            text-align: center;
            margin-bottom: 2rem;
        }
        .decision-approve {
            background-color: #d4edda;
            border-left: 5px solid #28a745;
            padding: 1rem;
            border-radius: 5px;
        }
        .decision-decline {
            background-color: #f8d7da;
            border-left: 5px solid #dc3545;
            padding: 1rem;
            border-radius: 5px;
        }
        .decision-review {
            background-color: #fff3cd;
            border-left: 5px solid #ffc107;
            padding: 1rem;
            border-radius: 5px;
        }
        .agent-log {
            background-color: #f0f0f0;
            padding: 0.5rem;
            margin: 0.25rem 0;
            border-radius: 3px;
            font-family: monospace;
            color: #333333;
        }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'workflow_result' not in st.session_state:
    st.session_state.workflow_result = None
if 'processing' not in st.session_state:
    st.session_state.processing = False


def display_header():
    """Show the main app header with metrics"""
    st.markdown('<div class="main-header">Social Support AI Workflow</div>', unsafe_allow_html=True)
    st.markdown("---")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Processing Time", "< 30 sec", delta="-99% vs manual")
    with col2:
        st.metric("Automation Rate", "90%", delta="+85%")
    with col3:
        st.metric("Agents Active", "5", delta="Multi-agent")
    with col4:
        st.metric("Languages", "2", delta="AR + EN")


def generate_test_applicant():
    """Generate a random test applicant for demo purposes"""
    import time
    # Using timestamp as seed so we get different data each time
    generator = SyntheticDataGenerator(seed=int(time.time() * 1000) % 1000000)
    applicant = generator.generate_applicant(include_conflicts=None, language_preference="both")
    applicant_data = asdict(applicant)
    # Map field names for validation
    applicant_data['applicant_name'] = applicant_data.get('name_english', '')
    return applicant_data


def display_applicant_info(applicant_data):
    """Display applicant information"""
    st.subheader("Applicant Profile")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write(f"**Name (EN):** {applicant_data.get('name_english', 'N/A')}")
        st.write(f"**Name (AR):** {applicant_data.get('name_arabic', 'N/A')}")
        st.write(f"**Age:** {applicant_data.get('age', 'N/A')}")
        st.write(f"**Nationality:** {applicant_data.get('nationality', 'N/A')}")
        st.write(f"**Family Size:** {applicant_data.get('family_size', 'N/A')}")
    
    with col2:
        st.write(f"**Monthly Income:** {applicant_data.get('monthly_income', 0):.0f} AED")
        st.write(f"**Employment:** {applicant_data.get('employment_status', 'N/A').title()}")
        st.write(f"**Housing:** {applicant_data.get('housing_status', 'N/A').title()}")
        st.write(f"**Credit Score:** {applicant_data.get('credit_score', 'N/A')}")
        st.write(f"**Data Quality:** {applicant_data.get('data_quality_score', 0):.1%}")
    
    if applicant_data.get('has_conflicts'):
        with st.expander("Data Conflicts Detected"):
            for conflict in applicant_data.get('conflict_details', []):
                st.warning(conflict)


def display_workflow_progress():
    """Display animated workflow progress"""
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    stages = [
        ("Extracting data from documents...", 20),
        ("Validating and normalizing data...", 40),
        ("Running ML eligibility model...", 60),
        ("LLM making final decision...", 80),
        ("Calculating support allocation...", 100)
    ]
    
    for stage, progress in stages:
        status_text.text(stage)
        progress_bar.progress(progress)
        time.sleep(0.5)
    
    status_text.text("Processing complete!")
    time.sleep(0.5)
    progress_bar.empty()
    status_text.empty()


def display_decision(result):
    """Display final decision with styling"""
    decision = result.get('final_decision', 'UNKNOWN')
    confidence = result.get('decision_confidence', 0)
    
    st.subheader("Final Decision")
    
    # Decision box with styling
    if decision == "APPROVE":
        decision_class = "decision-approve"
        emoji = "APPROVED"
        text_color = "#155724"
    elif decision == "DECLINE" or decision == "SOFT_DECLINE":
        decision_class = "decision-decline"
        emoji = "DECLINED"
        text_color = "#721c24"
    else:
        decision_class = "decision-review"
        emoji = "REVIEW"
        text_color = "#856404"
    
    st.markdown(f"""
    <div class="{decision_class}">
        <h2 style="margin: 0; color: {text_color};">{emoji} {decision}</h2>
        <p style="margin: 0.5rem 0 0 0; font-size: 1.1rem; color: {text_color};">
            Confidence: <strong>{confidence:.1%}</strong>
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Decision rationale
    if result.get('llm_decision', {}).get('decision_rationale'):
        st.write("**Rationale:**")
        st.info(result['llm_decision']['decision_rationale'])


def display_ml_prediction(result):
    """Display ML model prediction details"""
    ml_pred = result.get('ml_prediction', {})
    
    if not ml_pred:
        return
    
    st.subheader("ML Model Analysis")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            "ML Recommendation",
            ml_pred.get('decision', 'N/A')
        )
    
    with col2:
        st.metric(
            "Eligibility Probability",
            f"{ml_pred.get('probability_eligible', 0):.1%}"
        )
    
    with col3:
        data_quality = result.get('validation_results', {}).get('quality_score', 0)
        st.metric(
            "Data Quality",
            f"{data_quality:.1%}"
        )
    
    # Feature importance
    if ml_pred.get('feature_importance'):
        with st.expander("Top Predictive Features"):
            import pandas as pd
            features_df = pd.DataFrame([
                {"Feature": k.replace('_', ' ').title(), "Importance": v}
                for k, v in list(ml_pred['feature_importance'].items())[:5]
            ])
            st.bar_chart(features_df.set_index('Feature'))
    
    # Risk and support factors
    col1, col2 = st.columns(2)
    
    with col1:
        if ml_pred.get('risk_factors'):
            st.write("**Risk Factors:**")
            for factor in ml_pred['risk_factors']:
                st.write(f"- {factor}")
    
    with col2:
        if ml_pred.get('support_factors'):
            st.write("**Support Factors:**")
            for factor in ml_pred['support_factors']:
                st.write(f"- {factor}")


def display_support_allocation(result):
    """Display support package details"""
    support = result.get('support_allocation')
    
    if not support:
        return
    
    st.subheader("Support Package Allocated")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric(
            "Monthly Support Value",
            f"{support.get('total_monthly_value', 0):.0f} AED"
        )
    
    with col2:
        st.metric(
            "Support Duration",
            f"{support.get('duration_months', 0)} months"
        )
    
    # Financial support breakdown
    if support.get('financial_support'):
        with st.expander("Financial Support Breakdown"):
            for key, value in support['financial_support'].items():
                st.write(f"**{key.replace('_', ' ').title()}:** {value} AED")
    
    # Economic enablement
    if support.get('economic_enablement'):
        with st.expander("Economic Enablement Programs"):
            for key, value in support['economic_enablement'].items():
                if value:
                    st.write(f"**{key.replace('_', ' ').title()}:** {value}")
    
    # Conditions
    if support.get('conditions'):
        with st.expander("Conditions and Requirements"):
            for condition in support['conditions']:
                st.write(f"- {condition}")


def display_workflow_log(result):
    """Display agent workflow log"""
    with st.expander("Agent Workflow Log"):
        messages = result.get('workflow_messages', [])
        
        if not messages:
            st.info("No workflow messages available")
            return
        
        for msg in messages:
            st.markdown(f'<div class="agent-log">{msg}</div>', unsafe_allow_html=True)


def display_reasoning_steps(result):
    """Display LLM reasoning steps"""
    reasoning = result.get('llm_decision', {}).get('reasoning_steps', [])
    
    if not reasoning:
        return
    
    with st.expander("LLM Reasoning Process (ReAct Framework)"):
        for i, step in enumerate(reasoning, 1):
            st.write(f"**Step {i}:** {step}")


def main():
    """Main application"""
    display_header()
    
    # Sidebar
    with st.sidebar:
        st.header("Settings")
        
        # Mode selection
        mode = st.radio(
            "Select Mode",
            ["Generate Test Applicant", "Upload Applicant Data", "Demo Mode"]
        )
        
        st.markdown("---")
        
        # System info
        st.subheader("System Info")
        st.write(f"**App Version:** {settings.APP_VERSION}")
        st.write(f"**ML Model:** {settings.ML_MODEL_TYPE}")
        st.write(f"**LLM Model:** {settings.OLLAMA_MODEL}")
        st.write(f"**Approval Threshold:** {settings.APPROVAL_THRESHOLD:.0%}")
        
        st.markdown("---")
        
        # Documentation
        st.subheader("📚 Documentation")
        if st.button("View README"):
            st.write("See README.md in project root")
        
        if st.button("View Architecture"):
            st.write("See documentation/ folder")
    
    # Main content
    if mode == "Generate Test Applicant":
        st.header("🎲 Generate Synthetic Test Applicant")
        
        if st.button("🔄 Generate Random Applicant", type="primary"):
            with st.spinner("Generating applicant..."):
                applicant_data = generate_test_applicant()
                st.session_state.test_applicant = applicant_data
        
        if 'test_applicant' in st.session_state:
            applicant_data = st.session_state.test_applicant
            display_applicant_info(applicant_data)
            
            st.markdown("---")
            
            if st.button("Process Application", type="primary"):
                display_workflow_progress()
                
                with st.spinner("Running multi-agent workflow..."):
                    result = run_workflow(
                        applicant_id=applicant_data.get('applicant_id', 'TEST-001'),
                        applicant_data=applicant_data
                    )
                    st.session_state.workflow_result = result
                
                st.success("Processing complete!")
                st.rerun()
    
    elif mode == "Upload Applicant Data":
        st.header("Upload Applicant Data")
        
        uploaded_file = st.file_uploader(
            "Upload JSON file with applicant data",
            type=['json'],
            help="Upload a JSON file containing applicant information"
        )
        
        if uploaded_file:
            try:
                applicant_data = json.load(uploaded_file)
                display_applicant_info(applicant_data)
                
                if st.button("Process Application", type="primary"):
                    display_workflow_progress()
                    
                    result = run_workflow(
                        applicant_id=applicant_data.get('applicant_id', 'UPLOAD-001'),
                        applicant_data=applicant_data
                    )
                    st.session_state.workflow_result = result
                    st.rerun()
                    
            except json.JSONDecodeError:
                st.error("Invalid JSON file")
    
    else:  # Demo Mode
        st.header("Demo Mode - Quick Test")
        
        st.info("Click below to run a complete demo with pre-configured test data")
        
        if st.button("Run Complete Demo", type="primary"):
            display_workflow_progress()
            
            result = run_workflow(applicant_id="DEMO-001")
            st.session_state.workflow_result = result
            st.success("Demo complete!")
            st.rerun()
    
    # Display results if available
    if st.session_state.workflow_result:
        st.markdown("---")
        st.header("Processing Results")
        
        result = st.session_state.workflow_result
        
        # Main decision
        display_decision(result)
        
        st.markdown("---")
        
        # ML analysis
        display_ml_prediction(result)
        
        st.markdown("---")
        
        # Support allocation (if approved)
        if result.get('final_decision') == "APPROVE":
            display_support_allocation(result)
            st.markdown("---")
        
        # Detailed logs
        col1, col2 = st.columns(2)
        
        with col1:
            display_workflow_log(result)
        
        with col2:
            display_reasoning_steps(result)
        
        # Export results
        st.markdown("---")
        st.subheader("💾 Export Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("📥 Download JSON"):
                json_str = json.dumps(result, indent=2, default=str)
                st.download_button(
                    label="Download",
                    data=json_str,
                    file_name=f"result_{result.get('applicant_id', 'unknown')}.json",
                    mime="application/json"
                )
        
        with col2:
            if st.button("🔄 Process Another"):
                st.session_state.workflow_result = None
                st.rerun()


if __name__ == "__main__":
    main()
