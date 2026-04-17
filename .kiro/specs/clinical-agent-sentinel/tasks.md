# Implementation Plan: Clinical Agent Sentinel

## Overview

This implementation plan converts the Clinical Agent Sentinel design into sequential code tasks. The system is a multi-agent pipeline based on LangGraph that combines RAG (ChromaDB), diagnosis generation (Gemini 1.5 Pro), automated critical validation (structured outputs with Pydantic), and human supervision (Streamlit UI).

**Implementation approach**: Incremental construction from the base (data models, RAG) towards the orchestration layer (LangGraph) and finally the user interface (Streamlit).

## Tasks

- [x] 1. Initial project setup
  - Create directory structure (src/, data/, tests/)
  - Create requirements.txt with all dependencies
  - Create .env.example with required environment variables
  - Create __init__.py files in all Python packages
  - _Requirements: 10.1, 10.2, 10.4_

- [ ] 2. Implement data models and state management
  - [ ] 2.1 Create Pydantic models (DiagnosticOutput, AuditResult)
    - Implement src/models.py with both models
    - Include field validations (confidence 0-1, etc.)
    - Add examples in json_schema_extra
    - _Requirements: 11.1, 11.2_
  
  - [ ]* 2.2 Write property test for Pydantic validation
    - **Property 4: State Management Invariants**
    - **Validates: Requirements 5.3, 5.5**
  
  - [ ] 2.3 Create GraphState TypedDict
    - Implement src/state.py with GraphState definition
    - Include all required fields (clinical_case, retrieved_guidelines, etc.)
    - _Requirements: 5.1, 5.2_

- [ ] 3. Implement RAG retrieval system
  - [ ] 3.1 Create RAG retriever with ChromaDB
    - Implement src/tools/rag_retriever.py
    - Configure ChromaDB client with Gemini embeddings
    - Implement similarity search function (top-3)
    - _Requirements: 1.1, 1.2, 1.3_
  
  - [ ] 3.2 Create clinical guidelines dataset
    - Create data/guidelines/eular_acr_2019_lupus.txt with complete criteria
    - Include entry criterion (ANA >= 1:80)
    - Include clinical and immunological domains with scores
    - _Requirements: 12.1, 12.2_
  
  - [ ] 3.3 Implement ChromaDB initialization script
    - Create function to load guidelines from data/guidelines/
    - Generate embeddings and store in ChromaDB
    - Include metadata (disease, criteria_type, year)
    - _Requirements: 12.3, 12.5_
  
  - [ ]* 3.4 Write property test for guideline round-trip
    - **Property 1: Guideline Round-Trip Preservation**
    - **Validates: Requirements 1.5**
  
  - [ ]* 3.5 Write unit tests for RAG retriever
    - Test retrieval with valid query
    - Test retrieval with empty ChromaDB
    - Test connection error handling
    - _Requirements: 1.4_

- [ ] 4. Checkpoint - Verify RAG system functional
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 5. Implement prompt templates
  - [ ] 5.1 Create templates for Generator Agent
    - Implement src/prompts.py with generation template
    - Include sections for clinical case, guidelines, and optional feedback
    - _Requirements: 2.1_
  
  - [ ] 5.2 Create templates for Critic Agent
    - Add validation template to src/prompts.py
    - Include sections for proposed diagnosis and EULAR/ACR criteria
    - _Requirements: 3.1_

- [ ] 6. Implement Generator Agent
  - [ ] 6.1 Create Generator Agent node
    - Implement src/agents/generator.py
    - Configure Gemini 1.5 Pro with structured output (DiagnosticOutput)
    - Implement prompt construction logic with conditional feedback
    - Implement generate_node(state: GraphState) -> GraphState function
    - _Requirements: 2.1, 2.2, 2.3_
  
  - [ ]* 6.2 Write unit tests for Generator Agent
    - Test generation with valid case
    - Test generation with incomplete data
    - Test structured output validation
    - _Requirements: 2.4, 2.5_

- [ ] 7. Implement Critic Agent
  - [ ] 7.1 Create Critic Agent node
    - Implement src/agents/critic.py
    - Configure Gemini 1.5 Pro with structured output (AuditResult)
    - Implement validation logic against EULAR/ACR criteria
    - Implement critic_node(state: GraphState) -> GraphState function
    - _Requirements: 3.1, 3.2, 3.4_
  
  - [ ]* 7.2 Write property test for Critic validation logic
    - **Property 2: Critic Validation Logic**
    - **Validates: Requirements 3.4, 3.5**
  
  - [ ]* 7.3 Write unit tests for Critic Agent
    - Test validation of case meeting criteria
    - Test validation of case with ANA < 1:80
    - Test structured output validation
    - _Requirements: 3.3, 3.5_

- [ ] 8. Implement Router logic
  - [ ] 8.1 Create Router function
    - Implement src/agents/router.py
    - Implement router_function(state: GraphState) -> str function
    - Include max iterations logic (3)
    - Include warning_flag logic
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5_
  
  - [ ]* 8.2 Write property test for Router conditional logic
    - **Property 3: Router Conditional Logic**
    - **Validates: Requirements 4.1, 4.2, 4.3, 4.5**
  
  - [ ]* 8.3 Write unit tests for Router
    - Test routing with passed audit
    - Test routing with failed audit (iter < 3)
    - Test routing with max iterations reached
    - _Requirements: 4.4_

- [ ] 9. Checkpoint - Verify all agents work
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 10. Implement LangGraph workflow
  - [ ] 10.1 Create graph definition
    - Implement src/graph.py with StateGraph
    - Add nodes: retrieve, generate, critic, human_approval
    - Configure static edges: retrieve→generate, generate→critic
    - _Requirements: 6.1, 6.2_
  
  - [ ] 10.2 Configure conditional edges and entry/end points
    - Add conditional edges from critic using router_function
    - Configure entry point at retrieve
    - Configure END at human_approval
    - Compile graph
    - _Requirements: 6.3, 6.4, 6.5_
  
  - [ ] 10.3 Implement Human Approval node
    - Create human_approval_node(state: GraphState) -> GraphState function
    - Implement human_approved update logic
    - _Requirements: 7.1, 7.3, 7.4_
  
  - [ ]* 10.4 Write property test for Human Approval state updates
    - **Property 5: Human Approval State Updates**
    - **Validates: Requirements 7.3, 7.4**

- [ ] 11. Create evaluation dataset
  - [ ] 11.1 Create clinical evaluation cases
    - Create data/eval_cases.json with Clinical_Case structure
    - Include at least 2 true positive cases (valid Lupus)
    - Include at least 1 true negative case (not Lupus)
    - Include at least 2 trap cases (cases that fail without Critic)
    - _Requirements: 8.1, 8.2, 8.3, 8.4_
  
  - [ ]* 11.2 Write property test for Clinical Case parsing
    - **Property 6: Clinical Case Parsing**
    - **Validates: Requirements 8.5**
  
  - [ ]* 11.3 Write unit tests for case loading
    - Test parsing of valid case
    - Test handling of missing fields
    - Test data type validation
    - _Requirements: 8.5_

- [ ] 12. Implement Streamlit UI
  - [ ] 12.1 Create main interface
    - Implement main.py with Streamlit
    - Create title and system description
    - Implement dropdown selector for cases from eval_cases.json
    - _Requirements: 9.1, 10.3_
  
  - [ ] 12.2 Implement clinical case display
    - Show demographics in dedicated section
    - Show immunology and hematology in side-by-side columns
    - Show blood_chemistry
    - _Requirements: 9.2_
  
  - [ ] 12.3 Implement execution button and results display
    - Create "Run Diagnosis" button that invokes graph
    - Show diagnostic_output and audit_result in columns
    - Show warning if warning_flag is active
    - _Requirements: 9.3, 9.4_
  
  - [ ] 12.4 Implement Human Approval section
    - Create Approve/Reject buttons
    - Update state with human_approved based on interaction
    - Show confirmation message
    - _Requirements: 9.5, 7.2, 7.5_

- [ ] 13. Implement error handling and retry logic
  - [ ] 13.1 Create wrapper for LLM calls with retry
    - Implement safe_llm_call with exponential backoff
    - Handle Pydantic ValidationError
    - Handle Gemini API RateLimitError
    - Add error logging
  
  - [ ] 13.2 Implement fallback for RAG errors
    - Handle ChromaDB unavailable
    - Implement fallback to generic guidelines
    - Add user warnings

- [ ]* 14. Write integration tests
  - Test end-to-end: retrieve → generate → critic (pass) → approve
  - Test with regeneration: generate → critic (fail) → generate → critic (pass)
  - Test with max iterations: 3 regenerations → approve with warning

- [ ] 15. Final checkpoint - Verify complete system
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 16. Create documentation
  - [ ] 16.1 Create README.md
    - Include project description and objectives
    - Include setup instructions (installation, env vars)
    - Include usage instructions (how to run Streamlit)
    - Include clinical case examples
    - _Requirements: 10.5_
  
  - [ ] 16.2 Document project structure
    - Add architecture section to README
    - Document purpose of each directory and key file
    - Include graph flow diagram

## Notes

- Tasks marked with `*` are optional and can be skipped for a faster MVP
- Each task references specific requirements for traceability
- Checkpoints ensure incremental system validation
- Property tests validate universal correctness properties
- Unit tests validate specific examples and edge cases
- System uses Python 3.11+ as implementation language
- All LLM calls use Google Gemini 1.5 Pro with structured outputs
- Implementation flow goes from base (models, RAG) upwards (graph, UI)
