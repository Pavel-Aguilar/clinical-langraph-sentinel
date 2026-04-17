# Requirements Document

## Introduction

Clinical Agent Sentinel is a multi-agent system based on LangGraph that assists in the diagnosis of autoimmune diseases through the combination of Retrieval-Augmented Generation (RAG), automated critical validation, and human supervision. The system is designed as a portfolio project to demonstrate advanced AI Engineering architectures applied to the medical domain, specifically focused on autoimmune diseases such as Systemic Lupus Erythematosus.

## Glossary

- **Clinical_Agent_Sentinel**: The complete multi-agent diagnostic system
- **RAG_Retriever**: Component that retrieves relevant clinical guidelines from ChromaDB
- **Generator_Agent**: LLM agent that analyzes clinical data and proposes diagnoses
- **Critic_Agent**: LLM auditor agent that validates diagnoses against clinical criteria
- **Router**: Conditional logic component that decides flow based on validation
- **Human_Approval_Node**: Final node that enables human supervision of diagnosis
- **Clinical_Case**: Data structure with demographics, laboratory values, and expected diagnosis
- **Diagnostic_Output**: Structured result from Generator_Agent with proposed diagnosis
- **Audit_Result**: Structured result from Critic_Agent with validation verdict
- **ChromaDB**: Vector database for storing clinical guidelines
- **EULAR_ACR_Criteria**: Official clinical criteria for classification of autoimmune diseases
- **Streamlit_UI**: Web interface for system interaction

## Requirements

### Requirement 1: RAG Retrieval System

**User Story:** As an AI Engineer, I want to implement a RAG system with ChromaDB, to demonstrate retrieval integration with LLMs in medical applications.

#### Acceptance Criteria

1. THE RAG_Retriever SHALL store clinical guidelines in ChromaDB as vector embeddings
2. WHEN laboratory values are provided, THE RAG_Retriever SHALL retrieve the top 3 most relevant clinical guidelines
3. THE RAG_Retriever SHALL use Google Gemini embeddings for vectorization
4. WHEN no relevant guidelines are found, THE RAG_Retriever SHALL return an empty result set
5. FOR ALL valid Clinical_Case inputs, retrieving guidelines then formatting then parsing SHALL produce equivalent guideline content (round-trip property)

### Requirement 2: Generator Agent Implementation

**User Story:** As a system user, I want an LLM agent to analyze clinical data, to obtain an evidence-based preliminary diagnosis.

#### Acceptance Criteria

1. WHEN a Clinical_Case and retrieved guidelines are provided, THE Generator_Agent SHALL produce a Diagnostic_Output
2. THE Generator_Agent SHALL use Google Gemini 1.5 Pro as the underlying LLM
3. THE Diagnostic_Output SHALL include diagnosis name, confidence score, and clinical reasoning
4. THE Generator_Agent SHALL base its analysis on patient demographics, immunology labs, blood chemistry, and hematology
5. WHEN laboratory values are incomplete, THE Generator_Agent SHALL indicate insufficient data in the Diagnostic_Output

### Requirement 3: Critic Agent Validation

**User Story:** As an AI Engineer, I want to implement an auditor agent with structured outputs, to demonstrate critical validation of LLM outputs using Pydantic.

#### Acceptance Criteria

1. WHEN a Diagnostic_Output is provided, THE Critic_Agent SHALL validate it against EULAR_ACR_Criteria
2. THE Critic_Agent SHALL produce an Audit_Result with structured Pydantic schema
3. THE Audit_Result SHALL include pass/fail status, violated criteria, and corrective feedback
4. THE Critic_Agent SHALL verify mandatory criteria such as ANA >= 1:80 for Lupus diagnosis
5. WHEN a diagnosis violates clinical criteria, THE Audit_Result SHALL specify which criteria were violated

### Requirement 4: Conditional Routing Logic

**User Story:** As a system user, I want incorrect diagnoses to be automatically regenerated, to improve accuracy without manual intervention.

#### Acceptance Criteria

1. WHEN an Audit_Result indicates failure, THE Router SHALL direct flow back to Generator_Agent
2. WHEN an Audit_Result indicates pass, THE Router SHALL direct flow to Human_Approval_Node
3. THE Router SHALL limit regeneration attempts to a maximum of 3 iterations
4. WHEN maximum iterations are reached without passing, THE Router SHALL direct to Human_Approval_Node with warning flag
5. THE Router SHALL maintain iteration count in the graph state

### Requirement 5: LangGraph State Management

**User Story:** As an AI Engineer, I want to implement state management with TypedDict, to demonstrate proper state handling in LangGraph graphs.

#### Acceptance Criteria

1. THE Clinical_Agent_Sentinel SHALL define graph state using Python TypedDict
2. THE graph state SHALL include fields for clinical_case, retrieved_guidelines, diagnostic_output, audit_result, iteration_count, and human_approved
3. WHEN state is updated by any node, THE Clinical_Agent_Sentinel SHALL preserve all existing fields
4. THE graph state SHALL be accessible to all nodes in the execution flow
5. FOR ALL state transitions, the state schema SHALL remain valid according to TypedDict definition

### Requirement 6: Graph Architecture Implementation

**User Story:** As an AI Engineer, I want to build a multi-agent graph with LangGraph, to demonstrate complex AI workflow architectures.

#### Acceptance Criteria

1. THE Clinical_Agent_Sentinel SHALL implement nodes for retrieve, generate, critic, router, and human_approval
2. THE Clinical_Agent_Sentinel SHALL define edges: retrieve→generate, generate→critic, critic→router
3. THE Router SHALL implement conditional edges: router→generate (on fail), router→human_approval (on pass)
4. THE Clinical_Agent_Sentinel SHALL set retrieve as the entry point node
5. THE Clinical_Agent_Sentinel SHALL set human_approval as the END node

### Requirement 7: Human-in-the-Loop Integration

**User Story:** As a physician user, I want to review and approve final diagnoses, to maintain human supervision in clinical decisions.

#### Acceptance Criteria

1. THE Human_Approval_Node SHALL present the final Diagnostic_Output and Audit_Result to the user
2. THE Human_Approval_Node SHALL provide options to approve or reject the diagnosis
3. WHEN a diagnosis is approved, THE Human_Approval_Node SHALL update graph state with human_approved=True
4. WHEN a diagnosis is rejected, THE Human_Approval_Node SHALL update graph state with human_approved=False
5. THE Human_Approval_Node SHALL be the final node before graph termination

### Requirement 8: Evaluation Dataset

**User Story:** As an AI Engineer, I want to include clinical evaluation cases, to demonstrate system testing and validation.

#### Acceptance Criteria

1. THE Clinical_Agent_Sentinel SHALL include an eval_cases.json file with at least 5 clinical cases
2. EACH Clinical_Case SHALL include demographics, immunology labs, blood chemistry, hematology, and expected diagnosis
3. THE evaluation dataset SHALL include true positive cases, true negative cases, and trap cases
4. THE trap cases SHALL be designed to test scenarios where Generator_Agent might fail without Critic_Agent
5. WHEN a Clinical_Case is loaded, THE Clinical_Agent_Sentinel SHALL parse it into the correct state format

### Requirement 9: Streamlit User Interface

**User Story:** As a system user, I want an intuitive web interface, to easily interact with the diagnostic system.

#### Acceptance Criteria

1. THE Streamlit_UI SHALL provide a dropdown selector to choose from eval_cases.json
2. THE Streamlit_UI SHALL display selected case demographics and laboratory values
3. WHEN the user clicks "Run Diagnosis", THE Streamlit_UI SHALL execute the LangGraph pipeline
4. THE Streamlit_UI SHALL display the Generator_Agent diagnosis and Critic_Agent verdict side-by-side
5. THE Streamlit_UI SHALL provide a human approval section with approve/reject buttons

### Requirement 10: Project Structure and Dependencies

**User Story:** As an AI Engineer, I want a professional project structure, to demonstrate code organization best practices.

#### Acceptance Criteria

1. THE Clinical_Agent_Sentinel SHALL organize code into src/agents/, src/tools/, and src/ directories
2. THE Clinical_Agent_Sentinel SHALL include a requirements.txt with langchain, langgraph, langchain-google-genai, chromadb, streamlit, and pydantic
3. THE Clinical_Agent_Sentinel SHALL provide a main.py as the Streamlit entry point
4. THE Clinical_Agent_Sentinel SHALL include __init__.py files in all Python package directories
5. THE Clinical_Agent_Sentinel SHALL include a README.md with project description, setup instructions, and usage examples

### Requirement 11: Structured Output Validation

**User Story:** As an AI Engineer, I want to use Pydantic for structured outputs, to demonstrate robust validation of LLM responses.

#### Acceptance Criteria

1. THE Diagnostic_Output SHALL be defined as a Pydantic model with fields: diagnosis, confidence, reasoning
2. THE Audit_Result SHALL be defined as a Pydantic model with fields: passed, violated_criteria, feedback
3. WHEN Generator_Agent produces output, THE Clinical_Agent_Sentinel SHALL validate it against Diagnostic_Output schema
4. WHEN Critic_Agent produces output, THE Clinical_Agent_Sentinel SHALL validate it against Audit_Result schema
5. IF validation fails, THE Clinical_Agent_Sentinel SHALL raise a descriptive error with field-level details

### Requirement 12: Clinical Guidelines Storage

**User Story:** As an AI Engineer, I want to store EULAR/ACR clinical guidelines in ChromaDB, to demonstrate knowledge base preparation for RAG.

#### Acceptance Criteria

1. THE Clinical_Agent_Sentinel SHALL include EULAR/ACR 2019 criteria for Lupus in the knowledge base
2. THE Clinical_Agent_Sentinel SHALL store guidelines with metadata including disease name and criteria type
3. WHEN guidelines are added to ChromaDB, THE RAG_Retriever SHALL create vector embeddings
4. THE Clinical_Agent_Sentinel SHALL support adding new guidelines without code changes
5. WHEN ChromaDB is queried, THE RAG_Retriever SHALL return guidelines with similarity scores
