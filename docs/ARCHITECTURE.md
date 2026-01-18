# Architecture Documentation

## Overview

Multi-agent AI system for automating government social support application processing.

**Stack**: Python 3.10+, LangGraph, Ollama, scikit-learn, Streamlit

---

## System Architecture

### High-Level Design

```
┌─────────────────────────────────────────────┐
│         Streamlit Web UI (app.py)           │
└──────────────────┬──────────────────────────┘
                   │
┌──────────────────▼──────────────────────────┐
│    LangGraph Orchestrator (workflows/)      │
│  ┌────┐  ┌────┐  ┌────┐  ┌────┐  ┌────┐  │
│  │ E1 │→ │ E2 │→ │ E3 │→ │ E4 │→ │ E5 │  │
│  └────┘  └────┘  └────┘  └────┘  └────┘  │
│  Extract Validate  ML    LLM   Allocate   │
└─────────────────────────────────────────────┘
         │            │            │
    ┌────▼───┐   ┌───▼────┐   ┌──▼─────┐
    │  Data  │   │   ML   │   │  LLM   │
    │ Layer  │   │ Layer  │   │ Layer  │
    └────────┘   └────────┘   └────────┘
```

### Agent Workflow

**5-Stage Pipeline:**

1. **DataExtractor** → Multimodal data extraction (PDF, images, audio, CSV)
2. **Validator** → Entity resolution, conflict detection, quality scoring
3. **MLScorer** → Feature engineering (25+ features), RandomForest classification
4. **LLMDecider** → ReAct reasoning with Ollama, final decision
5. **SupportAllocator** → Calculate financial + enablement support

**Conditional Routing**: Low quality data (score < 0.6) → Escalate to human review

---

## Technology Stack

### Core Technologies

| Component | Technology | Rationale |
|-----------|-----------|-----------|
| **Orchestration** | LangGraph | Stateful multi-agent workflows, conditional routing |
| **LLM** | Ollama + Qwen2 | Local inference, privacy-preserving, zero API costs |
| **ML** | scikit-learn RandomForest | Interpretable, feature importance, robust |
| **UI** | Streamlit | Rapid development, Python-native |
| **Config** | Pydantic Settings | Type-safe, environment variable management |

### Key Design Decisions

**Why LangGraph?**
- Built-in state management (TypedDict)
- Conditional routing for quality-based escalation
- LangSmith integration for observability
- Checkpointing for long-running workflows

**Why Ollama?**
- On-premise (critical for sensitive government data)
- No API costs (OpenAI would cost $50-100/month)
- Multilingual support (Arabic + English)
- No vendor lock-in

**Why RandomForest?**
- Interpretable (feature importance for transparency)
- No hyperparameter tuning required
- Handles missing data and outliers
- Works with small datasets (500-1000 samples)

---

## Component Details

### 1. Data Extraction ([data/extractors.py](../data/extractors.py))

**Handles 4 modalities:**
- PDF forms (pypdf2)
- Images (OCR simulation)
- Audio (Speech-to-Text simulation)
- Tabular data (CSV/JSON parsing)

**Output**: Structured data + confidence score + metadata

### 2. Data Normalization ([data/normalizers.py](../data/normalizers.py))

**Key Functions:**
- **Entity Resolution**: Fuzzy string matching (handles Arabic diacritics)
- **Conflict Detection**: Identify data discrepancies across sources
- **Conflict Resolution**: Confidence-weighted averaging
- **Quality Scoring**: Completeness × Consistency × Validity

**Quality Threshold**: 0.6 (below → escalate to human)

### 3. ML Classification ([ml/classifiers.py](../ml/classifiers.py))

**Feature Engineering** (25+ features):
- Raw: income, family_size, age, employment_status
- Ratios: income_per_person, rent_to_income_ratio
- Derived: economic_vulnerability, employability_index
- Interactions: income × age, family_size × employment

**Model**: RandomForestClassifier (100 trees, max_depth=10)

**Output**: Probability (0-1), binary decision, feature importance, rationale

### 4. LLM Decision Agent ([agents/decision_agent.py](../agents/decision_agent.py))

**ReAct Framework**:
1. Thought: Analyze ML prediction + data quality
2. Thought: Consider special circumstances
3. Thought: Evaluate policy compliance
4. Decision: APPROVE / DECLINE / ESCALATE

**Fallback**: Rule-based decision if Ollama unavailable

### 5. Support Allocation ([agents/decision_agent.py](../agents/decision_agent.py))

**Formula**:
```python
base_amount = 1500  # AED per month
family_multiplier = 1 + (family_size - 1) * 0.15
vulnerability_multiplier = 1 + economic_vulnerability * 0.3
financial_support = base_amount * family_multiplier * vulnerability_multiplier
```

**Also includes**: Vocational training, education subsidies, healthcare access

---

## Workflow State Management

### State Schema

```python
class WorkflowState(TypedDict):
    applicant_id: str
    raw_data: Dict
    normalized_data: Optional[Dict]
    ml_prediction: Optional[Dict]
    final_decision: Optional[Dict]
    support_allocation: Optional[Dict]
    workflow_messages: List[str]
    errors: List[str]
```

### Execution Flow

**Happy Path** (high-quality data):
```
Extract (1.5s) → Validate (0.2s) → ML (0.1s) → LLM (12s) → Allocate (0.05s)
Total: ~14 seconds
```

**Escalation Path** (low-quality data):
```
Extract → Validate → Quality Check FAILS → Escalate to Human
```

---

## Error Handling

### Failure Modes & Mitigation

| Failure | Detection | Mitigation |
|---------|-----------|------------|
| **OCR Failure** | confidence < 0.5 | Partial data + error flag → escalate |
| **Data Conflicts** | quality_score < 0.6 | Weighted resolution or escalate |
| **Model Missing** | FileNotFoundError | Rule-based fallback |
| **Ollama Down** | ConnectionError | Rule-based decision (ML > 0.6 → approve) |
| **Parse Error** | JSON decode fail | Retry with stricter prompt, then escalate |

### Graceful Degradation

System operates in fallback mode when:
- LLM unavailable → Rule-based decisions
- Low quality data → Human review
- Model missing → Rule-based scoring

---

## Performance Characteristics

| Metric | Value |
|--------|-------|
| **Processing Time** | < 30 seconds per application |
| **Automation Rate** | 90% (10% escalated to human) |
| **ML Accuracy** | ~85% on synthetic data |
| **Data Quality** | Average 92% after normalization |

### Bottlenecks

1. **LLM Inference** (10-15s) - Dominates total time
2. **OCR Processing** (1-2s) - Variable based on image quality
3. **Feature Engineering** (0.1s) - Negligible

---

## Security & Privacy

### Data Protection

- **Local Processing**: All data stays on-premise (Ollama)
- **No External APIs**: Zero data sent to cloud services
- **Audit Trail**: Complete logging of all decisions
- **Access Control**: Pydantic settings for configuration management

### Compliance

- **Explainability**: Feature importance + LLM reasoning steps
- **Reproducibility**: Deterministic ML + logged LLM prompts
- **Appeal Process**: Human review for escalated cases

---

## Deployment

### Prerequisites

```bash
# System requirements
Python 3.10+
8GB RAM minimum
Ollama (https://ollama.ai)

# Installation
pip install -r requirements.txt
python quick_setup.py
streamlit run app.py
```

### Configuration

See [config/settings.py](../config/settings.py) for environment variables:
- `OLLAMA_BASE_URL`: Ollama server URL (default: localhost:11434)
- `OLLAMA_MODEL`: Model name (default: qwen2.5-coder:1.5b)
- `APPROVAL_THRESHOLD`: ML threshold for auto-approval (default: 0.70)
- `MIN_QUALITY_SCORE`: Data quality threshold (default: 0.60)

---

## Observability

### LangSmith Integration (Optional)

Set environment variables:
```bash
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=<your-key>
LANGCHAIN_PROJECT=social-support-workflow
```

**Provides**:
- Agent execution traces
- LLM prompt/response logging
- Performance metrics
- Error tracking

---

## Future Enhancements

### Production Readiness

- Database integration (PostgreSQL)
- REST API (FastAPI)
- Authentication & authorization
- Rate limiting & queuing

### Advanced Features

- SHAP values for ML explainability
- Multi-language support expansion
- Fraud detection agent
- Automated model retraining pipeline

---

## References

- **LangGraph**: https://langchain-ai.github.io/langgraph/
- **Ollama**: https://ollama.ai
- **ReAct Paper**: https://arxiv.org/abs/2210.03629
- **scikit-learn**: https://scikit-learn.org
