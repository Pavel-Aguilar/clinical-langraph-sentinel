import os
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from src.state import GraphState

def retrieve_node(state: GraphState) -> GraphState:
    """
    Real RAG Node: Queries local ChromaDB for clinical guidelines 
    based on the patient's history.
    """
    print("--- RAG NODE: Querying local ChromaDB (PDF Guidelines) ---")
    
    # 1. Setup Embeddings to match the ingestion
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001"
    )
    
    persist_path = os.getenv("CHROMADB_PATH", "./data/chromadb")
    
    # 2. Connect to the local vector store
    db = Chroma(
        collection_name="clinical_guidelines",
        embedding_function=embeddings,
        persist_directory=persist_path
    )
    
    # 3. Formulate the query using the patient's clinical history
    clinical_history = state["clinical_case"].get("demographics", {}).get("clinical_history", "autoimmune symptoms")
    
    # 4. Perform similarity search (retrieve top 3 most relevant chunks)
    docs = db.similarity_search(clinical_history, k=3)
    
    # 5. Extract text content
    retrieved_content = [doc.page_content for doc in docs]
    
    return {"retrieved_guidelines": retrieved_content}
