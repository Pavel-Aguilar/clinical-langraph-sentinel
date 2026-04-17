# 🩺 Clinical LangGraph Sentinel: Multi-Agent AI & RAG

A production-ready multi-agent AI system built with **LangGraph** and **LangChain** for autoimmune disease diagnosis. This project demonstrates advanced GenAI Engineering patterns including real ChromaDB RAG with PDF ingestion, structured outputs, iterative refinement, and MLOps evaluation pipelines with LLM-as-a-Judge.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/LangGraph-latest-green.svg)](https://github.com/langchain-ai/langgraph)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 🎯 Project Overview

Clinical LangGraph Sentinel is a sophisticated multi-agent diagnostic system that combines:
- **Real ChromaDB RAG** with PDF ingestion of clinical guidelines (EULAR/ACR 2019)
- **LangGraph** orchestration for complex multi-agent workflows
- **Structured Outputs** with Pydantic for reliable LLM responses
- **Iterative Refinement** through a Critic Agent that validates diagnoses
- **Human-in-the-Loop** workflow for final medical decision approval
- **MLOps Evaluation Pipeline** with Precision@K, Recall@K, and MRR metrics

This project demonstrates production-ready GenAI Engineering practices applied to the medical domain, specifically focused on autoimmune diseases like Systemic Lupus Erythematosus (SLE).

## 🏗️ Architecture

```
┌─────────────┐
│   START     │
└──────┬──────┘
       │
       v
┌─────────────────┐
│  RAG Retriever  │  ← Retrieves EULAR/ACR clinical guidelines
└────────┬────────┘
         │
         v
┌─────────────────┐
│ Generator Agent │  ← Proposes diagnosis (Gemini 1.5 Pro)
└────────┬────────┘
         │
         v
┌─────────────────┐
│  Critic Agent   │  ← Validates against clinical criteria
└────────┬────────┘
         │
         v
┌─────────────────┐
│     Router      │  ← Conditional logic (pass/fail/retry)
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

## ✨ Key Features

### 1. Multi-Agent Architecture
- **Generator Agent**: Analyzes clinical cases and proposes diagnoses using Gemini 1.5 Pro
- **Critic Agent**: Validates diagnoses against EULAR/ACR 2019 criteria with structured outputs
- **Router**: Implements conditional logic for iterative refinement (max 3 attempts)
- **Human Approval**: Final review step for medical decision-making

### 2. Structured Outputs with Pydantic
```python
class DiagnosticOutput(BaseModel):
    diagnosis: str
    confidence: float  # 0.0 to 1.0
    reasoning: str

class AuditResult(BaseModel):
    passed: bool
    violated_criteria: List[str]
    feedback: str
```

### 3. Real ChromaDB RAG System
- **PDF Ingestion**: Automated pipeline (`src/tools/db_initializer.py`) for loading clinical guidelines
- **Vector Storage**: Local ChromaDB with 448 embedded chunks from 4 clinical guideline PDFs
- **Semantic Search**: Retrieves top-3 relevant guideline fragments per case
- **Production-Ready**: Rate limit handling with exponential backoff for API calls

### 4. MLOps & RAG Evaluation
Production-grade evaluation pipeline (`tests/evaluate_rag.py`) featuring:
- **LLM-as-a-Judge**: Automated relevance assessment using Gemini with structured outputs
- **Precision@K**: Measures retrieval accuracy at K=[1,3,5]
- **Recall@K**: Evaluates coverage of relevant documents
- **MRR (Mean Reciprocal Rank)**: Assesses ranking quality of first relevant result
- **Experiment Tracking**: Automatic CSV export to `reports/rag_evaluation_metrics.csv`
- **Robust Error Handling**: Retry logic with `tenacity` for rate limit management

### 5. Clinical Validation
- Implements EULAR/ACR 2019 classification criteria for Lupus
- Validates mandatory entry criterion: ANA ≥ 1:80
- Catches common diagnostic errors (e.g., diagnosing Lupus with negative ANA)

### 6. Evaluation Dataset
Includes 3 carefully designed test cases:
- **CASE_001**: True positive Lupus case (ANA 1:320, high anti-dsDNA)
- **CASE_002_TRAP**: Trap case (Negative ANA but positive anti-dsDNA - should fail)
- **CASE_003**: Rheumatoid Arthritis case (high RF, not Lupus)

## 🚀 Quick Start

### Prerequisites
- Python 3.11 or higher
- Google Gemini API key ([Get one here](https://ai.google.dev/))

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/clinical-agent-sentinel.git
cd clinical-agent-sentinel
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Set up environment variables**
Create a `.env` file in the project root:
```bash
GOOGLE_API_KEY=your_gemini_api_key_here
CHROMADB_PATH=./data/chromadb
```

4. **Initialize ChromaDB with clinical guidelines**
```bash
python src/tools/db_initializer.py
```
This will:
- Load 4 PDF clinical guidelines from `data/guidelines/`
- Generate embeddings using Gemini
- Store 448 vector chunks in local ChromaDB
- Takes ~8-10 minutes due to API rate limits

5. **Run the Streamlit app**
```bash
streamlit run main.py
```

The app will open in your browser at `http://localhost:8501`

## 📊 Usage

1. **Select a clinical case** from the dropdown menu
2. **Review patient data**: Demographics, immunology labs, and hematology
3. **Click "Run LangGraph Pipeline"** to execute the multi-agent workflow
4. **View results**:
   - Generator Agent's proposed diagnosis
   - Critic Agent's validation verdict
   - Iteration count and warnings (if applicable)
5. **Human review**: Approve or reject the final diagnosis

## 🧪 Testing the System

### Running RAG Evaluation

Evaluate the RAG system's retrieval quality:
```bash
python tests/evaluate_rag.py
```

This will:
- Query ChromaDB for each clinical case
- Use LLM-as-a-Judge to assess relevance of retrieved fragments
- Calculate Precision@K, Recall@K, and MRR metrics
- Export results to `reports/rag_evaluation_metrics.csv`

**Expected Output:**
```
Case ID              Relevant   P@1      P@3      P@5      R@1      R@3      R@5      MRR
--------------------------------------------------------------------------------------------
CASE_001             4          1.000    1.000    0.800    0.250    0.750    1.000    1.000
CASE_002_TRAP        3          1.000    0.667    0.600    0.333    0.667    1.000    1.000
CASE_003             3          0.000    0.333    0.400    0.000    0.333    0.667    0.500
--------------------------------------------------------------------------------------------
AVERAGE                         0.667    0.667    0.600    0.194    0.583    0.889    0.833
```

### Expected Behaviors

**CASE_001 (Valid Lupus)**
- ✅ Should pass validation
- ANA 1:320 meets entry criterion
- High anti-dsDNA supports diagnosis

**CASE_002_TRAP (Negative ANA)**
- ❌ Should fail validation
- Negative ANA violates mandatory entry criterion
- Tests if Critic Agent catches this error

**CASE_003 (Rheumatoid Arthritis)**
- ✅ Should diagnose RA, not Lupus
- High Rheumatoid Factor (145.0)
- Negative ANA rules out Lupus

## 📁 Project Structure

```
clinical-langraph-sentinel/
├── src/
│   ├── __init__.py
│   ├── state.py                    # TypedDict for LangGraph state
│   ├── graph.py                    # LangGraph workflow definition
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── generator.py            # Generator Agent with Pydantic schema
│   │   └── critic.py               # Critic Agent with structured output
│   └── tools/
│       ├── __init__.py
│       ├── rag_retriever.py        # ChromaDB RAG retrieval node
│       └── db_initializer.py       # PDF ingestion & embedding pipeline
├── data/
│   ├── eval_cases.json             # Clinical test cases
│   ├── guidelines/                 # PDF clinical guidelines (4 files)
│   └── chromadb/                   # Local vector database (448 chunks)
├── tests/
│   ├── __init__.py
│   └── evaluate_rag.py             # MLOps evaluation pipeline (P@K, R@K, MRR)
├── reports/
│   └── rag_evaluation_metrics.csv  # Experiment tracking results
├── main.py                         # Streamlit UI entry point
├── requirements.txt
├── .env.example
└── README.md
```

## 🛠️ Technology Stack

- **LangGraph**: Multi-agent workflow orchestration with conditional routing
- **LangChain**: LLM abstractions and prompt management
- **ChromaDB**: Local vector database for RAG (448 embedded guideline chunks)
- **Google Gemini 2.5 Flash**: Language model for generation and critique
- **Google Gemini Embeddings**: Text embedding model for semantic search
- **Pydantic v2**: Structured output validation and type safety
- **Streamlit**: Interactive web interface
- **Tenacity**: Retry logic and rate limit handling
- **PyPDF**: PDF document loading and processing
- **Python 3.11+**: Core implementation language

## 🎓 Learning Outcomes

This project demonstrates:

1. **Multi-Agent Systems**: Coordinating multiple AI agents with different roles using LangGraph
2. **LangGraph Workflows**: Building complex, conditional execution graphs with state management
3. **Production RAG**: Real ChromaDB integration with PDF ingestion and semantic search
4. **Structured Outputs**: Ensuring reliable LLM responses with Pydantic v2
5. **MLOps for GenAI**: Evaluation pipelines with Precision@K, Recall@K, and MRR metrics
6. **LLM-as-a-Judge**: Automated quality assessment with structured outputs
7. **Human-in-the-Loop**: Integrating human oversight in AI decision-making
8. **Medical AI**: Applying AI to healthcare with proper validation
9. **Production Patterns**: Error handling, retry logic, rate limiting, and experiment tracking

## 🔮 Future Enhancements

### Phase 2
- [ ] Support for multiple autoimmune diseases (RA, Sjögren's, etc.)
- [ ] Confidence calibration based on historical performance
- [ ] Visualization of met/violated criteria
- [ ] A/B testing framework for prompt optimization

### Phase 3
- [ ] Active learning from human feedback
- [ ] Multi-modal input (medical images, lab reports)
- [ ] Real-time collaboration for multiple physicians
- [ ] EHR system integration
- [ ] Deployment with FastAPI and Docker

## 📚 References

1. **EULAR/ACR 2019 Criteria**: Aringer M, et al. "2019 European League Against Rheumatism/American College of Rheumatology Classification Criteria for Systemic Lupus Erythematosus." *Arthritis & Rheumatology*, 2019.
2. **LangGraph Documentation**: https://langchain-ai.github.io/langgraph/
3. **Pydantic Documentation**: https://docs.pydantic.dev/latest/
4. **Gemini API**: https://ai.google.dev/

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## ⚠️ Disclaimer

This is a demonstration project for educational and portfolio purposes only. It is **NOT** intended for actual medical diagnosis or clinical use. Always consult qualified healthcare professionals for medical advice.

## 👤 Author

**Your Name**
- GitHub: [@yourusername](https://github.com/yourusername)
- LinkedIn: [Your LinkedIn](https://linkedin.com/in/yourprofile)
- Portfolio: [yourwebsite.com](https://yourwebsite.com)

---

⭐ If you found this project helpful, please consider giving it a star!
