"""
RAG Evaluation Pipeline: Precision@K, Recall@K, and MRR Metrics

This script evaluates the quality of our RAG system using LLM-as-a-Judge
methodology to calculate Precision@K, Recall@K, and Mean Reciprocal Rank (MRR)
metrics for clinical guideline retrieval.

Production-grade features:
- MRR (Mean Reciprocal Rank) calculation
- CSV export for experiment tracking
- Rate limit handling with retries
"""

import os
import json
import csv
import time
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

# Load environment variables
load_dotenv()


# Pydantic model for LLM-as-a-Judge structured output
class RelevanceJudgment(BaseModel):
    """Structured output for relevance judgment by LLM."""
    is_relevant: bool = Field(
        description="True if the retrieved fragment contains medical information useful for diagnosing or auditing this specific clinical case, False otherwise"
    )
    reasoning: str = Field(
        description="Brief explanation of why this fragment is or isn't relevant to the case"
    )


def load_clinical_cases(filepath: str = "data/eval_cases.json") -> List[Dict]:
    """Load clinical cases from JSON file."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def setup_rag_system():
    """Initialize RAG system with ChromaDB and embeddings."""
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001"
    )
    
    persist_path = os.getenv("CHROMADB_PATH", "./data/chromadb")
    
    db = Chroma(
        collection_name="clinical_guidelines",
        embedding_function=embeddings,
        persist_directory=persist_path
    )
    
    return db


def retrieve_documents(db, query: str, k: int = 5) -> List[Dict]:
    """
    Retrieve top-k documents from ChromaDB.
    
    Returns list of dicts with 'content' and 'metadata'.
    """
    docs = db.similarity_search(query, k=k)
    return [{"content": doc.page_content, "metadata": doc.metadata} for doc in docs]


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=4, max=10),
    retry=retry_if_exception_type((Exception,)),
    reraise=True
)
def judge_relevance(case: Dict, fragment: str, llm) -> RelevanceJudgment:
    """
    Use LLM-as-a-Judge to determine if a retrieved fragment is relevant
    to the clinical case.
    
    Includes retry logic with exponential backoff for rate limit handling.
    """
    # Construct the clinical case summary
    case_summary = f"""
Clinical Case ID: {case['case_id']}
Demographics: Age {case['demographics']['age']}, Sex {case['demographics']['sex']}
Clinical History: {case['demographics']['clinical_history']}
Immunology: ANA={case['immunology']['ANA']}, anti-dsDNA={case['immunology']['anti_dsDNA']}, anti-Sm={case['immunology']['anti_Sm']}
Hematology: WBC={case['hematology']['WBC']}, Hemoglobin={case['hematology']['hemoglobin']}, Platelets={case['hematology']['platelets']}
"""
    
    prompt = f"""You are a medical expert evaluating the relevance of clinical guideline fragments for diagnostic decision-making.

CLINICAL CASE:
{case_summary}

RETRIEVED GUIDELINE FRAGMENT:
{fragment}

TASK: Determine if this guideline fragment contains medical information that would be useful for:
1. Diagnosing this patient's condition
2. Auditing a proposed diagnosis for this patient
3. Understanding relevant diagnostic criteria or clinical markers

Consider the fragment relevant if it discusses:
- Diagnostic criteria related to the patient's symptoms or lab results
- Clinical markers mentioned in the case (e.g., ANA, anti-dsDNA, WBC)
- Conditions that match the patient's presentation
- Differential diagnosis considerations

Consider the fragment NOT relevant if it:
- Discusses unrelated medical conditions
- Contains only administrative or procedural information
- Is too generic without actionable diagnostic information

Provide your judgment:"""
    
    try:
        # Invoke LLM with structured output
        structured_llm = llm.with_structured_output(RelevanceJudgment)
        result = structured_llm.invoke(prompt)
        return result
    except Exception as e:
        print(f"      ⚠ Rate limit or timeout encountered, retrying... ({str(e)[:50]})")
        raise  # Let tenacity handle the retry


def calculate_precision_at_k(relevance_judgments: List[bool], k: int) -> float:
    """
    Calculate Precision@K: (Number of relevant items in top-K) / K
    """
    if k == 0:
        return 0.0
    relevant_in_top_k = sum(relevance_judgments[:k])
    return relevant_in_top_k / k


def calculate_recall_at_k(relevance_judgments: List[bool], k: int, total_relevant: int) -> float:
    """
    Calculate Recall@K: (Number of relevant items in top-K) / (Total relevant items)
    
    For this exercise, we use the total relevant found in top-5 as the denominator.
    """
    if total_relevant == 0:
        return 0.0
    relevant_in_top_k = sum(relevance_judgments[:k])
    return relevant_in_top_k / total_relevant


def calculate_mrr(relevance_judgments: List[bool]) -> float:
    """
    Calculate Mean Reciprocal Rank (MRR).
    
    MRR = 1 / rank of first relevant item
    If no relevant items found, MRR = 0.0
    
    Args:
        relevance_judgments: List of boolean relevance judgments in rank order
        
    Returns:
        MRR score (0.0 to 1.0)
    """
    for rank, is_relevant in enumerate(relevance_judgments, start=1):
        if is_relevant:
            return 1.0 / rank
    return 0.0


def save_results_to_csv(results: List[Dict], avg_metrics: Dict, output_path: str = "reports/rag_evaluation_metrics.csv"):
    """
    Save evaluation results to CSV file for experiment tracking.
    
    Creates two sections:
    1. Per-case metrics
    2. Average metrics across all cases
    """
    # Create reports directory if it doesn't exist
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', newline='', encoding='utf-8') as csvfile:
        # Write metadata
        csvfile.write(f"# RAG Evaluation Report\n")
        csvfile.write(f"# Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        csvfile.write(f"# Total Cases: {len(results)}\n")
        csvfile.write("\n")
        
        # Write per-case results
        csvfile.write("# Per-Case Metrics\n")
        fieldnames = ['case_id', 'total_relevant', 'precision@1', 'precision@3', 'precision@5', 
                      'recall@1', 'recall@3', 'recall@5', 'mrr']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
        
        csvfile.write("\n")
        
        # Write average metrics
        csvfile.write("# Average Metrics\n")
        avg_fieldnames = ['metric', 'value']
        avg_writer = csv.DictWriter(csvfile, fieldnames=avg_fieldnames)
        avg_writer.writeheader()
        
        for metric_name, metric_value in avg_metrics.items():
            avg_writer.writerow({'metric': metric_name, 'value': f"{metric_value:.4f}"})
    
    print(f"✓ Results exported to: {output_path}")
    print()


def evaluate_rag_system():
    """
    Main evaluation pipeline for RAG system.
    """
    print("=" * 80)
    print("RAG EVALUATION PIPELINE - Precision@K and Recall@K Metrics")
    print("=" * 80)
    print()
    
    # 1. Load clinical cases
    print("[1/5] Loading clinical cases...")
    cases = load_clinical_cases()
    print(f"✓ Loaded {len(cases)} clinical cases")
    print()
    
    # 2. Setup RAG system
    print("[2/5] Initializing RAG system (ChromaDB + Embeddings)...")
    db = setup_rag_system()
    print("✓ RAG system initialized")
    print()
    
    # 3. Setup LLM-as-a-Judge
    print("[3/5] Initializing LLM-as-a-Judge (Gemini 2.0 Flash)...")
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        temperature=0.0
    )
    print("✓ LLM-as-a-Judge initialized")
    print()
    
    # 4. Evaluate each case
    print("[4/5] Evaluating RAG retrieval for each case...")
    print()
    
    results = []
    k_values = [1, 3, 5]
    
    for idx, case in enumerate(cases, 1):
        case_id = case['case_id']
        clinical_history = case['demographics']['clinical_history']
        
        print(f"  Case {idx}/{len(cases)}: {case_id}")
        print(f"  Query: {clinical_history}")
        
        # Retrieve top-5 documents
        retrieved_docs = retrieve_documents(db, clinical_history, k=5)
        print(f"  Retrieved {len(retrieved_docs)} documents")
        
        # Judge relevance for each retrieved document
        relevance_judgments = []
        for doc_idx, doc in enumerate(retrieved_docs, 1):
            judgment = judge_relevance(case, doc['content'], llm)
            relevance_judgments.append(judgment.is_relevant)
            print(f"    Doc {doc_idx}: {'✓ Relevant' if judgment.is_relevant else '✗ Not Relevant'}")
        
        # Calculate total relevant (for recall denominator)
        total_relevant = sum(relevance_judgments)
        
        # Calculate MRR
        mrr = calculate_mrr(relevance_judgments)
        
        # Calculate metrics for different K values
        case_metrics = {
            'case_id': case_id,
            'total_relevant': total_relevant,
            'mrr': mrr
        }
        
        for k in k_values:
            precision = calculate_precision_at_k(relevance_judgments, k)
            recall = calculate_recall_at_k(relevance_judgments, k, total_relevant)
            case_metrics[f'precision@{k}'] = precision
            case_metrics[f'recall@{k}'] = recall
        
        results.append(case_metrics)
        print()
    
    # 5. Generate report
    print("[5/5] Generating evaluation report...")
    print()
    print("=" * 90)
    print("RAG EVALUATION RESULTS")
    print("=" * 90)
    print()
    
    # Print table header
    print(f"{'Case ID':<20} {'Relevant':<10} {'P@1':<8} {'P@3':<8} {'P@5':<8} {'R@1':<8} {'R@3':<8} {'R@5':<8} {'MRR':<8}")
    print("-" * 90)
    
    # Print results for each case
    for result in results:
        print(f"{result['case_id']:<20} "
              f"{result['total_relevant']:<10} "
              f"{result['precision@1']:.3f}    "
              f"{result['precision@3']:.3f}    "
              f"{result['precision@5']:.3f}    "
              f"{result['recall@1']:.3f}    "
              f"{result['recall@3']:.3f}    "
              f"{result['recall@5']:.3f}    "
              f"{result['mrr']:.3f}")
    
    print("-" * 90)
    
    # Calculate and print average metrics
    avg_metrics = {}
    for k in k_values:
        avg_metrics[f'avg_precision@{k}'] = sum(r[f'precision@{k}'] for r in results) / len(results)
        avg_metrics[f'avg_recall@{k}'] = sum(r[f'recall@{k}'] for r in results) / len(results)
    avg_metrics['avg_mrr'] = sum(r['mrr'] for r in results) / len(results)
    
    print(f"{'AVERAGE':<20} {'':<10} "
          f"{avg_metrics['avg_precision@1']:.3f}    "
          f"{avg_metrics['avg_precision@3']:.3f}    "
          f"{avg_metrics['avg_precision@5']:.3f}    "
          f"{avg_metrics['avg_recall@1']:.3f}    "
          f"{avg_metrics['avg_recall@3']:.3f}    "
          f"{avg_metrics['avg_recall@5']:.3f}    "
          f"{avg_metrics['avg_mrr']:.3f}")
    
    print()
    print("=" * 90)
    
    # Export results to CSV
    save_results_to_csv(results, avg_metrics)
    
    print("=" * 90)
    print("✓ Evaluation completed successfully!")
    print("=" * 90)
    
    return results


if __name__ == "__main__":
    try:
        evaluate_rag_system()
    except Exception as e:
        print(f"\n❌ Error during evaluation: {str(e)}")
        raise
