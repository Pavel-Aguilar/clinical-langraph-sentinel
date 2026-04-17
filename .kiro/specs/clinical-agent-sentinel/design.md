# Design Document: Clinical Agent Sentinel

## Overview

Clinical Agent Sentinel is a multi-agent system based on LangGraph that implements an AI-assisted diagnostic pipeline for autoimmune diseases. The system combines Retrieval-Augmented Generation (RAG), automated critical validation through structured outputs, and human supervision in an iterative workflow.

### System Objectives

1. **Advanced AI Engineering Demonstration**: Implement a complex multi-agent architecture using LangGraph
2. **RAG in Medical Domain**: Integrate clinical guideline retrieval with diagnosis generation
3. **Automated Critical Validation**: Use structured outputs (Pydantic) for diagnosis auditing
4. **Human-in-the-Loop**: Maintain human supervision in critical clinical decisions

### Design Principles

- **Separation of Concerns**: Each agent has a specific function (generation, critique, routing)
- **Immutable State**: Graph state is updated in a controlled manner using TypedDict
- **Structured Validation**: All LLM outputs are validated with Pydantic schemas
- **Limited Iteration**: Maximum 3 regeneration attempts to avoid infinite loops
- **Traceability**: Every system decision is auditable and explainable

## Architecture

### High-Level Architecture

The system follows a directed graph architecture with specialized nodes:

```
┌─────────────┐
│   START     │
└──────┬──────┘
       │
       v
┌─────────────────┐
│  RAG Retriever  │  ← Retrieves clinical guidelines from ChromaDB
└────────┬────────┘
         │
         v
┌─────────────────┐
│ Generator Agent │  ← Generates preliminary diagnosis (Gemini 1.5 Pro)
└────────┬────────┘
         │
         v
┌─────────────────┐
│  Critic Agent   │  ← Validates diagnosis against EULAR/ACR criteria
└────────┬────────┘
         │
         v
┌─────────────────┐
│     Router      │  ← Conditional decision based on validation
└────┬───────┬────┘
     │       │
     │       └──────────┐
     │ (pass)           │ (fail, iter < 3)
     │                  │
     v                  v
┌─────────────────┐    │
│ Human Approval  │    │
└────────┬────────┘    │
         │             │
         v             │
      ┌─────┐          │
      │ END │          │
      └─────┘          │
         ^             │
         │             │
         └─────────────┘
```

### Technology Stack

- **LangGraph**: Multi-agent flow orchestration
- **LangChain**: Abstractions for LLMs and RAG
- **Google Gemini 1.5 Pro**: Language model for generation and critique
- **ChromaDB**: Vector database for clinical guideline storage
- **Pydantic v2**: Structured output validation
- **Streamlit**: Web user interface
- **Python 3.11+**: Implementation language

### Data Flow

1. **Input**: User selects clinical case from eval_cases.json
2. **Retrieval**: System retrieves top-3 relevant clinical guidelines based on labs
3. **Generation**: LLM analyzes case + guidelines → generates Diagnostic_Output
4. **Validation**: Critic Agent validates diagnosis → generates Audit_Result
5. **Routing**: 
   - If passes validation → Human Approval
   - If fails and iter < 3 → Regenerate with feedback
   - If iter >= 3 → Human Approval with warning
6. **Human Review**: Physician approves/rejects final diagnosis

## Components and Interfaces

### 1. Graph State (TypedDict)

```python
from typing import TypedDict, Optional, List

class GraphState(TypedDict):
    """Shared state of the LangGraph graph"""
    clinical_case: dict  # Clinical case with demographics + labs
    retrieved_guidelines: List[str]  # Top-3 retrieved guidelines
    diagnostic_output: Optional[dict]  # Output from Generator Agent
    audit_result: Optional[dict]  # Output from Critic Agent
    iteration_count: int  # Regeneration counter
    human_approved: Optional[bool]  # Final human decision
    warning_flag: bool  # True if max iterations reached without passing
```

### 2. Pydantic Models

```python
from pydantic import BaseModel, Field
from typing import List

class DiagnosticOutput(BaseModel):
    """Structured output from Generator Agent"""
    diagnosis: str = Field(description="Name of proposed diagnosis")
    confidence: float = Field(ge=0.0, le=1.0, description="Diagnosis confidence (0-1)")
    reasoning: str = Field(description="Detailed clinical reasoning")
    
    class Config:
        json_schema_extra = {
            "example": {
                "diagnosis": "Systemic Lupus Erythematosus",
                "confidence": 0.85,
                "reasoning": "Patient presents ANA 1:320, positive anti-dsDNA..."
            }
        }

class AuditResult(BaseModel):
    """Structured output from Critic Agent"""
    passed: bool = Field(description="True if diagnosis meets clinical criteria")
    violated_criteria: List[str] = Field(
        default_factory=list,
        description="List of violated EULAR/ACR criteria"
    )
    feedback: str = Field(description="Corrective feedback for regeneration")
    
    class Config:
        json_schema_extra = {
            "example": {
                "passed": False,
                "violated_criteria": ["ANA < 1:80 required for Lupus"],
                "feedback": "Lupus diagnosis requires ANA >= 1:80..."
            }
        }
```

### 3. RAG Retriever Node

**Responsibility**: Retrieve relevant clinical guidelines from ChromaDB

**Signature**:
```python
def retrieve_node(state: GraphState) -> GraphState:
    """
    Retrieves top-3 clinical guidelines based on laboratory values
    
    Args:
        state: Current graph state with clinical_case
        
    Returns:
        Updated state with retrieved_guidelines
    """
    pass
```

**Implementation**:
- Extracts laboratory values from clinical_case
- Constructs query string: "ANA: {value}, anti-dsDNA: {value}, ..."
- Uses ChromaDB.similarity_search(query, k=3)
- Returns state with populated retrieved_guidelines

**Dependencies**:
- Initialized ChromaDB client
- "clinical_guidelines" collection with Gemini embeddings

### 4. Generator Agent Node

**Responsibility**: Generate preliminary diagnosis using LLM

**Signature**:
```python
def generate_node(state: GraphState) -> GraphState:
    """
    Generates diagnosis based on clinical case and retrieved guidelines
    
    Args:
        state: State with clinical_case and retrieved_guidelines
        
    Returns:
        Updated state with diagnostic_output
    """
    pass
```

**Implementation**:
- Constructs prompt with:
  - Clinical case (demographics + labs)
  - Retrieved clinical guidelines
  - Critic feedback (if iteration_count > 0)
- Calls Gemini 1.5 Pro with structured output (DiagnosticOutput schema)
- Validates output with Pydantic
- Returns state with diagnostic_output

**Prompt Template**:
```
You are a medical diagnostic assistant specialized in autoimmune diseases.

CLINICAL CASE:
{clinical_case}

RELEVANT CLINICAL GUIDELINES:
{retrieved_guidelines}

{feedback_section}  # Only if iteration_count > 0

Analyze the case and provide a structured diagnosis.
```

### 5. Critic Agent Node

**Responsibility**: Validate diagnosis against clinical criteria

**Signature**:
```python
def critic_node(state: GraphState) -> GraphState:
    """
    Validates diagnosis against EULAR/ACR 2019 criteria
    
    Args:
        state: State with diagnostic_output
        
    Returns:
        Updated state with audit_result
    """
    pass
```

**Implementation**:
- Extracts diagnostic_output from state
- Constructs prompt with:
  - Proposed diagnosis
  - Laboratory values from case
  - EULAR/ACR 2019 criteria for diagnosed disease
- Calls Gemini 1.5 Pro with structured output (AuditResult schema)
- Validates output with Pydantic
- Returns state with audit_result

**Validation Logic** (for Lupus):
- ANA >= 1:80 (mandatory criterion)
- EULAR/ACR score >= 10 points
- Verify clinical and immunological criteria

### 6. Router (Conditional Logic)

**Responsibility**: Decide next node based on validation

**Signature**:
```python
def router_function(state: GraphState) -> str:
    """
    Determines next node based on audit_result and iteration_count
    
    Args:
        state: State with audit_result and iteration_count
        
    Returns:
        "regenerate" | "approve"
    """
    pass
```

**Routing Logic**:
```python
if state["iteration_count"] >= 3:
    # Maximum iterations reached
    state["warning_flag"] = True
    return "approve"
    
if state["audit_result"]["passed"]:
    return "approve"
else:
    state["iteration_count"] += 1
    return "regenerate"
```

### 7. Human Approval Node

**Responsibility**: Present final diagnosis for human review

**Signature**:
```python
def human_approval_node(state: GraphState) -> GraphState:
    """
    Final node that presents diagnosis for human approval
    
    Args:
        state: Complete state with diagnostic_output and audit_result
        
    Returns:
        State with updated human_approved
    """
    pass
```

**Implementation**:
- In Streamlit context: Renders UI with diagnosis and audit
- Waits for user interaction (approve/reject buttons)
- Updates state["human_approved"] based on decision
- Returns final state

## Data Models

### Clinical Case Structure

```python
{
    "case_id": "CASE_001",
    "demographics": {
        "age": 32,
        "sex": "F",
        "ethnicity": "Hispanic"
    },
    "immunology": {
        "ANA": "1:320",
        "anti_dsDNA": "Positive",
        "anti_Sm": "Negative",
        "anti_RNP": "Positive",
        "anti_SSA": "Negative",
        "anti_SSB": "Negative"
    },
    "blood_chemistry": {
        "C3": 75,  # mg/dL (normal: 90-180)
        "C4": 12,  # mg/dL (normal: 10-40)
        "creatinine": 1.2  # mg/dL
    },
    "hematology": {
        "WBC": 3200,  # cells/μL
        "lymphocytes": 800,  # cells/μL
        "platelets": 95000  # cells/μL
    },
    "expected_diagnosis": "Systemic Lupus Erythematosus"
}
```

### ChromaDB Document Structure

```python
{
    "id": "eular_acr_2019_lupus",
    "document": """
    EULAR/ACR 2019 Classification Criteria for SLE
    
    Entry criterion: ANA ≥ 1:80
    
    Clinical domains:
    - Constitutional: Fever (2 points)
    - Hematologic: Leukopenia (3 points), Thrombocytopenia (4 points)
    - Neuropsychiatric: Delirium (2 points), Psychosis (3 points)
    ...
    
    Immunologic domains:
    - Anti-dsDNA or Anti-Sm: 6 points
    - Antiphospholipid antibodies: 2 points
    - Low complement (C3 or C4): 3 points
    ...
    
    Classification: ≥10 points with entry criterion met
    """,
    "metadata": {
        "disease": "Systemic Lupus Erythematosus",
        "criteria_type": "EULAR/ACR 2019",
        "year": 2019
    }
}
```

## Correctness Properties

*A property is a characteristic or behavior that must remain true in all valid executions of a system - essentially, a formal statement about what the system should do. Properties serve as a bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Guideline Round-Trip Preservation

*For any* set of retrieved clinical guidelines, if they are formatted for the prompt and then parsed back, the essential clinical content must be preserved equivalently.

**Validates: Requirements 1.5**

### Property 2: Critic Validation Logic

*For any* Diagnostic_Output proposing Systemic Lupus Erythematosus, if the ANA value is less than 1:80, the Critic_Agent must produce an Audit_Result with passed=False and "ANA < 1:80" in violated_criteria.

**Validates: Requirements 3.4, 3.5**

### Property 3: Router Conditional Logic

*For any* graph state:
- If audit_result.passed is True and iteration_count < 3, router must return "approve"
- If audit_result.passed is False and iteration_count < 3, router must return "regenerate" and increment iteration_count
- If iteration_count >= 3, router must return "approve" and set warning_flag=True, regardless of audit_result

**Validates: Requirements 4.1, 4.2, 4.3, 4.5**

### Property 4: State Management Invariants

*For any* state update performed by a graph node:
- All existing fields in the state must be preserved (no fields removed)
- The resulting state must comply with the TypedDict definition (GraphState)
- Data types of each field must remain valid

**Validates: Requirements 5.3, 5.5**

### Property 5: Human Approval State Updates

*For any* graph state in the Human Approval Node:
- If user approves diagnosis, human_approved must update to True
- If user rejects diagnosis, human_approved must update to False
- No other state field should be modified during approval/rejection

**Validates: Requirements 7.3, 7.4**

### Property 6: Clinical Case Parsing

*For any* valid Clinical_Case in JSON format, parsing it to graph state format must produce a dictionary containing all required fields (demographics, immunology, blood_chemistry, hematology) with correct data types.

**Validates: Requirements 8.5**

## Error Handling

### Error Categories

1. **Validation Errors** (Pydantic)
   - DiagnosticOutput doesn't meet schema
   - AuditResult doesn't meet schema
   - Handling: Log error + retry with modified prompt

2. **LLM Errors**
   - Gemini API timeout
   - Rate limiting
   - Handling: Exponential backoff + retry (max 3 attempts)

3. **RAG Errors**
   - ChromaDB unavailable
   - No relevant guidelines found
   - Handling: Fallback to generic guidelines + user warning

4. **State Errors**
   - Invalid graph state
   - Missing fields in TypedDict
   - Handling: Raise exception + log for debugging

### Error Recovery Strategy

```python
def safe_llm_call(prompt: str, schema: Type[BaseModel], max_retries: int = 3):
    """Wrapper with retry logic for LLM calls"""
    for attempt in range(max_retries):
        try:
            response = llm.invoke(prompt, response_format=schema)
            return schema.parse_obj(response)
        except ValidationError as e:
            if attempt == max_retries - 1:
                raise
            # Modify prompt with validation feedback
            prompt = f"{prompt}\n\nPREVIOUS ERROR: {e}\nPlease fix the output format."
        except RateLimitError:
            time.sleep(2 ** attempt)  # Exponential backoff
    raise Exception("Max retries exceeded")
```

## Testing Strategy

### Dual Testing Approach

The system requires two complementary types of testing:

1. **Unit Tests**: Verify specific examples, edge cases, and error conditions
2. **Property-Based Tests**: Verify universal properties across multiple generated inputs

### Property-Based Testing Configuration

**Framework**: Hypothesis (Python)

**Configuration**:
- Minimum 100 iterations per property test
- Each test must reference its property from the design document
- Tag format: `# Feature: clinical-agent-sentinel, Property {number}: {property_text}`

**Property Test Example**:
```python
from hypothesis import given, strategies as st

@given(
    ana_value=st.integers(min_value=0, max_value=10000),
    diagnosis=st.just("Systemic Lupus Erythematosus")
)
def test_critic_validates_ana_requirement(ana_value, diagnosis):
    """
    Feature: clinical-agent-sentinel, Property 2: Critic Validation Logic
    
    For any Diagnostic_Output proposing Lupus, if ANA < 1:80,
    Critic must return passed=False with violated_criteria
    """
    diagnostic_output = DiagnosticOutput(
        diagnosis=diagnosis,
        confidence=0.8,
        reasoning=f"Patient has ANA {ana_value}"
    )
    
    clinical_case = {"immunology": {"ANA": f"1:{ana_value}"}}
    audit_result = critic_agent.validate(diagnostic_output, clinical_case)
    
    if ana_value < 80:
        assert audit_result.passed == False
        assert any("ANA" in criterion for criterion in audit_result.violated_criteria)
    else:
        # ANA requirement met, other criteria may still fail
        pass
```

### Unit Testing Focus

Unit tests should cover:

1. **Specific Examples**:
   - Typical Lupus case that passes validation
   - Lupus case that fails due to low ANA
   - Case with incomplete data

2. **Edge Cases**:
   - State with iteration_count = 3 (exact limit)
   - Empty clinical guidelines from ChromaDB
   - DiagnosticOutput with confidence = 0.0 or 1.0

3. **Integration Points**:
   - ChromaDB connection and retrieval
   - Gemini API calls with structured outputs
   - Streamlit UI rendering

4. **Error Conditions**:
   - Pydantic validation failures
   - LLM timeout/rate limiting
   - Invalid graph state

### Integration Testing

**End-to-End Scenarios**:
1. Complete case: retrieve → generate → critic (pass) → approve
2. Case with regeneration: retrieve → generate → critic (fail) → generate → critic (pass) → approve
3. Case with max iterations: 3 regenerations → approve with warning

**Test Data**: Use eval_cases.json with known cases

### Manual Testing (Streamlit UI)

- Verify dropdown loads cases correctly
- Verify diagnosis and audit display side-by-side
- Verify approve/reject buttons work
- Verify warning shows when iteration_count >= 3

## Implementation Notes

### Project Structure

```
clinical-agent-sentinel/
├── src/
│   ├── __init__.py
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── generator.py      # Generator Agent implementation
│   │   ├── critic.py          # Critic Agent implementation
│   │   └── router.py          # Router logic
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── rag_retriever.py   # ChromaDB RAG implementation
│   │   └── state_manager.py   # Graph state utilities
│   ├── models.py              # Pydantic models
│   ├── graph.py               # LangGraph definition
│   └── prompts.py             # Prompt templates
├── data/
│   ├── eval_cases.json        # Evaluation dataset
│   └── guidelines/            # Clinical guidelines for ChromaDB
│       └── eular_acr_2019_lupus.txt
├── tests/
│   ├── __init__.py
│   ├── test_properties.py     # Property-based tests
│   ├── test_units.py          # Unit tests
│   └── test_integration.py    # Integration tests
├── main.py                    # Streamlit entry point
├── requirements.txt
└── README.md
```

### Dependencies (requirements.txt)

```
langchain>=0.1.0
langgraph>=0.0.20
langchain-google-genai>=1.0.0
chromadb>=0.4.0
streamlit>=1.30.0
pydantic>=2.0.0
hypothesis>=6.90.0  # For property-based testing
pytest>=7.4.0
python-dotenv>=1.0.0
```

### Environment Variables

```bash
GOOGLE_API_KEY=<your_gemini_api_key>
CHROMADB_PATH=./data/chromadb
```

### LangGraph Graph Definition

```python
from langgraph.graph import StateGraph, END

# Create graph
workflow = StateGraph(GraphState)

# Add nodes
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("generate", generate_node)
workflow.add_node("critic", critic_node)
workflow.add_node("human_approval", human_approval_node)

# Add static edges
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", "critic")

# Add conditional edges from router
workflow.add_conditional_edges(
    "critic",
    router_function,
    {
        "regenerate": "generate",
        "approve": "human_approval"
    }
)

# Configure entry point and end
workflow.set_entry_point("retrieve")
workflow.add_edge("human_approval", END)

# Compile graph
app = workflow.compile()
```

### Streamlit UI Structure

```python
import streamlit as st
import json

st.title("Clinical Agent Sentinel")
st.subheader("AI-Assisted Diagnosis for Autoimmune Diseases")

# Load evaluation cases
with open("data/eval_cases.json") as f:
    eval_cases = json.load(f)

# Case selector
case_id = st.selectbox("Select Clinical Case", [c["case_id"] for c in eval_cases])
selected_case = next(c for c in eval_cases if c["case_id"] == case_id)

# Display case details
st.write("### Patient Demographics")
st.json(selected_case["demographics"])

st.write("### Laboratory Values")
col1, col2 = st.columns(2)
with col1:
    st.write("**Immunology**")
    st.json(selected_case["immunology"])
with col2:
    st.write("**Hematology**")
    st.json(selected_case["hematology"])

# Run diagnosis button
if st.button("Run Diagnosis"):
    with st.spinner("Running multi-agent pipeline..."):
        result = app.invoke({"clinical_case": selected_case, "iteration_count": 0})
    
    # Display results
    col1, col2 = st.columns(2)
    with col1:
        st.write("### Generator Agent Diagnosis")
        st.json(result["diagnostic_output"])
    with col2:
        st.write("### Critic Agent Verdict")
        st.json(result["audit_result"])
    
    # Human approval section
    st.write("### Human Review")
    if result.get("warning_flag"):
        st.warning("⚠️ Maximum iterations reached without passing validation")
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("✅ Approve Diagnosis"):
            st.success("Diagnosis approved by human reviewer")
    with col2:
        if st.button("❌ Reject Diagnosis"):
            st.error("Diagnosis rejected by human reviewer")
```

## Performance Considerations

### Latency Targets

- RAG Retrieval: < 500ms
- Generator Agent: < 5s (LLM call)
- Critic Agent: < 3s (LLM call)
- Total pipeline (1 iteration): < 10s
- Total pipeline (3 iterations): < 25s

### Optimization Strategies

1. **Caching**:
   - Cache clinical guideline embeddings
   - Cache retrieval results for identical cases

2. **Parallel Execution**:
   - Not applicable (sequential flow by design)

3. **Prompt Optimization**:
   - Minimize prompt length without losing context
   - Use few-shot examples only when necessary

4. **Batch Processing**:
   - For multiple case evaluation, process in batch

## Security Considerations

### Data Privacy

- **PHI Protection**: Clinical cases are synthetic (no real patient data)
- **API Keys**: Store in environment variables, never in code
- **Logs**: Don't log complete clinical data, only case IDs

### Input Validation

- Validate Clinical_Case structure before processing
- Sanitize user inputs in Streamlit
- Validate laboratory value ranges

### LLM Safety

- Use structured outputs to prevent prompt injection
- Validate all LLM outputs with Pydantic
- Implement rate limiting to prevent abuse

## Future Enhancements

### Phase 2 Features

1. **Multi-Disease Support**: Extend beyond Lupus (Rheumatoid Arthritis, Sjögren's, etc.)
2. **Confidence Calibration**: Adjust confidence scores based on historical performance
3. **Explanation Visualization**: Diagrams of met/violated criteria
4. **Audit Trail**: Complete decision logging for compliance

### Phase 3 Features

1. **Active Learning**: Incorporate human feedback to improve system
2. **Multi-Modal Input**: Support medical images (biopsies, X-rays)
3. **Real-Time Collaboration**: Multiple physicians reviewing cases simultaneously
4. **EHR Integration**: Connect with electronic health record systems

## Appendix

### EULAR/ACR 2019 Criteria Summary

**Entry Criterion**: ANA ≥ 1:80 (mandatory)

**Clinical Domains** (max score per domain):
- Constitutional: Fever (2)
- Hematologic: Leukopenia (3), Thrombocytopenia (4), Autoimmune hemolysis (4)
- Neuropsychiatric: Delirium (2), Psychosis (3), Seizure (5)
- Mucocutaneous: Alopecia (2), Oral ulcers (2), Acute cutaneous lupus (6)
- Serosal: Pleural/pericardial effusion (5), Acute pericarditis (6)
- Musculoskeletal: Joint involvement (6)
- Renal: Proteinuria (4), Renal biopsy Class II/V (8), Class III/IV (10)

**Immunologic Domains**:
- Antiphospholipid antibodies (2)
- Low complement C3 or C4 (3)
- Anti-dsDNA or Anti-Sm (6)

**Classification**: ≥10 points with entry criterion met = SLE

### Glossary of Medical Terms

- **ANA (Antinuclear Antibodies)**: Antibodies against cell nucleus components
- **Anti-dsDNA**: Antibodies against double-stranded DNA (Lupus-specific)
- **Anti-Sm**: Antibodies against Smith antigen (Lupus-specific)
- **C3/C4**: Complement components (low in active Lupus)
- **Leukopenia**: Low white blood cell count (< 4000/μL)
- **Thrombocytopenia**: Low platelet count (< 100,000/μL)

### References

1. Aringer M, et al. "2019 European League Against Rheumatism/American College of Rheumatology Classification Criteria for Systemic Lupus Erythematosus." Arthritis & Rheumatology, 2019.
2. LangChain Documentation: https://python.langchain.com/
3. LangGraph Documentation: https://langchain-ai.github.io/langgraph/
4. Pydantic V2 Documentation: https://docs.pydantic.dev/latest/
5. ChromaDB Documentation: https://docs.trychroma.com/
