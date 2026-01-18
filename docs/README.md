# Social Support AI Workflow System

**An AI-Powered System for Processing Social Support Applications**

---

## Table of Contents
- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Key Features](#key-features)
- [Technology Stack](#technology-stack)
- [Quick Start](#quick-start)
- [Usage Guide](#usage-guide)
- [Project Structure](#project-structure)

---

## Overview

This system automates processing social support applications. It takes what normally takes **5-20 days** and does it in **under 30 minutes** with around **90% automation**.

### How it works
1. **Extracts** data from different sources (PDFs, scanned documents, audio files, etc.)
2. **Validates** the data and resolves any conflicts
3. **Scores** eligibility with a machine learning model
4. **Makes the final decision** using an LLM agent
5. **Calculates** the support package if approved

### Key Capabilities
- **Multimodal Processing**: Text, images, audio, tabular data
- **Multilingual**: Arabic + English support
- **Agentic AI**: 5 specialized agents orchestrated via LangGraph
- **Explainable**: Complete reasoning traces and feature importance
- **Observable**: LangSmith integration for debugging
- **Scalable**: Modular architecture, easy to extend

---

## System Architecture

### Architecture Diagrams

For visual representation of the system design:
- **[High-Level Architecture Diagram](../High_level_Architecture_Diagram.png)**
- **[Component Diagram](../Component_Diagram.png)**

### Workflow State Management
- **LangGraph** manages state across agents
- Each agent reads/writes to shared state
- Conditional routing based on data quality
- Complete audit trail of decisions

---

##  Key Features

### 1. Multimodal Data Processing
- **PDFs**: Application forms, employment letters, bank statements
- **Images**: ID cards, passports (OCR with Tesseract/EasyOCR)
- **Audio**: Interview recordings (Speech-to-Text simulation)
- **Structured**: JSON credit reports, CSV data

### 2. Advanced Data Validation
- **Entity Resolution**: Fuzzy matching for name variations ("Ahmed Al-Mansouri" = "A. Mansouri")
- **Conflict Detection**: Identifies inconsistencies across sources
- **Conflict Resolution**: Confidence-weighted strategies
- **Quality Scoring**: 0-100% data quality assessment

### 3. ML-Powered Eligibility Scoring
- **RandomForest Classifier**: 100 trees, robust to outliers
- **Feature Engineering**: 25+ engineered features
  - Income ratios (income/poverty_line)
  - Economic vulnerability scores
  - Employability indices
- **Explainability**: Feature importance + SHAP values (production)

### 4. LLM Decision Making
- **ReAct Framework**: Reason → Act → Observe loop
- **Ollama Integration**: Local LLM (privacy-preserving)
- **Qwen2 Model**: Multilingual, efficient (1.5B-7B params)
- **Structured Output**: Consistent JSON responses

### 5. Observable & Debuggable
- **LangSmith Tracing**: Complete workflow visualization
- **Agent-level Logs**: Track each agent's actions
- **Error Handling**: Graceful degradation with fallbacks

---

## Technology Stack

### Core Technologies (Justifications)

| Technology | Purpose | Why This Choice |
|------------|---------|----------------|
| **Python 3.8+** | Programming language | Industry standard for AI/ML, rich ecosystem |
| **LangChain** | LLM framework | De facto standard for LLM apps, active development |
| **LangGraph** | Agent orchestration | State-of-the-art for multi-agent systems (2024) |
| **Ollama** | LLM hosting | Free, local, private, no API costs |
| **Qwen2** | LLM model | Open-source, multilingual (AR/EN), efficient |
| **scikit-learn** | ML framework | Battle-tested, well-documented, easy to use |
| **RandomForest** | Classifier | Interpretable, robust, no tuning needed |
| **Streamlit** | Frontend | Rapid prototyping, Python-native, interactive |
| **LangSmith** | Observability | Best-in-class for LLM debugging |
| **Pandas** | Data processing | Standard for tabular data manipulation |
| **Pydantic** | Configuration | Type-safe settings, validation |

### Key Libraries
- **Data Processing**: pandas, numpy
- **ML**: scikit-learn, scipy
- **NLP**: transformers, sentence-transformers
- **Multimodal**: Pillow, pytesseract, pypdf2
- **Agent Framework**: langchain, langgraph, langsmith
- **Validation**: pydantic, pydantic-settings
- **UI**: streamlit, plotly, altair

### Architecture Patterns
- **Factory Pattern**: Multimodal extractor routes to specific handlers
- **Strategy Pattern**: Conflict resolution with pluggable strategies
- **State Machine**: LangGraph workflow with state transitions
- **Observer Pattern**: LangSmith tracing observes all agent actions

---

## Quick Start

### Prerequisites
- Python 3.10 or higher
- 8GB RAM minimum
- Ollama (optional, for LLM features)

### Installation

**1. Clone Repository**
```bash
git clone <repository-url>
cd Social-Support-Application-Workflow-Automation
```

**2. Install Dependencies**
```bash
# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate

# Activate (macOS/Linux)
source .venv/bin/activate

# Install packages
pip install -r requirements.txt
```

**3. Install Ollama (Optional)**
- Download from [https://ollama.ai](https://ollama.ai)
- Run: `ollama pull qwen2.5-coder:1.5b`
- System works in fallback mode without Ollama

**4. Setup and Train Model**
```bash
python quick_setup.py
```
This generates training data, trains the ML model, and verifies the installation (~30 seconds).

**5. Launch Application**
```bash
streamlit run app.py
```
Opens browser at `http://localhost:8501`

### Quick Test

1. Click **"Generate Random Applicant"** to create test data
2. Click **"Process Application"** to run the workflow
3. View results: Decision, confidence, reasoning, and support allocation

---

##  Usage Guide

### Running the Workflow

#### Python API
```python
from workflows.orchestrator import run_workflow

# Process an application
result = run_workflow(
    applicant_id="APP-12345",
    document_sources=[
        "docs/application.pdf",
        "docs/id_card.jpg",
        "docs/bank_statement.pdf"
    ]
)

print(f"Decision: {result['final_decision']}")
print(f"Confidence: {result['decision_confidence']:.1%}")
```

#### Command Line
```bash
# Test specific components
python -m data.extractors
python -m data.normalizers
python -m ml.classifiers
python -m agents.decision_agent
```

### Configuration

Edit `.env` file (copy from `.env.example`):
```bash
# LangSmith Tracing (Optional)
LANGCHAIN_API_KEY=your_key_here
LANGCHAIN_PROJECT=social-support-workflow

# Model Configuration
OLLAMA_MODEL=qwen2:1.5b
ML_MODEL_TYPE=random_forest

# Decision Thresholds
APPROVAL_THRESHOLD=0.70
REVIEW_THRESHOLD=0.40
```

---

## Project Structure

```
SOCIAL-SUPPORT-APPLICATION-WORKFLOW-AUTOMATION/
│
├── config/                      # Configuration management
│   └── settings.py             # Pydantic settings (env vars)
│
├── data/                        # Data processing
│   ├── extractors.py           # Multimodal extraction (OCR, STT, etc.)
│   └── normalizers.py          # Validation, entity resolution, conflicts
│
├── ml/                          # Machine learning
│   └── classifiers.py          # RandomForest eligibility scorer
│
├── agents/                      # LLM agents
│   └── decision_agent.py       # ReAct decision agent + support allocator
│
├── workflows/                   # Orchestration
│   └── orchestrator.py         # LangGraph multi-agent workflow
│
├── utils/                       # Utilities
│   ├── logging_config.py       # Structured logging
│   └── synthetic_data.py       # Test data generator
│
├── models/                      # Saved ML models
│   └── eligibility_classifier.pkl
│
├── synthetic_data/              # Generated test data
│   └── test_applicants.json
│
├── logs/                        # Application logs
│
├── app.py                       # Streamlit UI application
├── quick_setup.py               # ML model training script
├── requirements.txt             # Python dependencies
├── .env.example                 # Environment template
├── README.md                    # This file
└── case_study.txt              # Original assessment requirements
```

---

## Key Technologies

- **LangGraph**: Multi-agent orchestration
- **Ollama**: Local LLM inference
- **scikit-learn**: Machine learning
- **Streamlit**: Interactive UI
- **Pydantic**: Configuration management
