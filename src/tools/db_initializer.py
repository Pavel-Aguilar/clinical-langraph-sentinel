"""
ChromaDB Initialization Script for Clinical Guidelines

This script loads PDF clinical guidelines from data/guidelines/,
splits them into chunks, generates embeddings using Google Gemini,
and stores them in a local ChromaDB collection.
"""

import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import chromadb
from chromadb.config import Settings

# Load environment variables
load_dotenv()

# Configuration
GUIDELINES_DIR = "./data/guidelines"
CHROMA_DB_DIR = "./data/chromadb"
COLLECTION_NAME = "clinical_guidelines"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def initialize_chromadb():
    """
    Initialize ChromaDB with clinical guidelines from PDF files.
    
    Steps:
    1. Load all PDFs from data/guidelines/
    2. Split documents into chunks
    3. Generate embeddings using Google Gemini
    4. Store in ChromaDB collection 'clinical_guidelines'
    """
    
    print("=" * 60)
    print("Clinical Guidelines Ingestion - ChromaDB Initialization")
    print("=" * 60)
    
    # Step 1: Load PDFs
    print(f"\n[1/4] Loading PDFs from {GUIDELINES_DIR}...")
    
    if not os.path.exists(GUIDELINES_DIR):
        raise FileNotFoundError(f"Guidelines directory not found: {GUIDELINES_DIR}")
    
    loader = PyPDFDirectoryLoader(GUIDELINES_DIR)
    documents = loader.load()
    
    print(f"✓ Loaded {len(documents)} pages from PDF files")
    
    # Step 2: Split into chunks
    print(f"\n[2/4] Splitting documents into chunks...")
    print(f"   - Chunk size: {CHUNK_SIZE} characters")
    print(f"   - Chunk overlap: {CHUNK_OVERLAP} characters")
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    
    chunks = text_splitter.split_documents(documents)
    print(f"✓ Created {len(chunks)} text chunks")
    
    # Step 3: Initialize embeddings
    print(f"\n[3/4] Initializing Google Gemini embeddings...")
    
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY not found in environment variables")
    
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key
    )
    print(f"✓ Embeddings model initialized: models/gemini-embedding-001")
    
    # Step 4: Store in ChromaDB
    print(f"\n[4/4] Storing vectors in ChromaDB...")
    print(f"   - Database path: {CHROMA_DB_DIR}")
    print(f"   - Collection name: {COLLECTION_NAME}")
    
    # Create ChromaDB directory if it doesn't exist
    Path(CHROMA_DB_DIR).mkdir(parents=True, exist_ok=True)
    
    # Initialize ChromaDB client
    client = chromadb.PersistentClient(
        path=CHROMA_DB_DIR,
        settings=Settings(anonymized_telemetry=False)
    )
    
    # Delete existing collection if it exists (for clean re-initialization)
    try:
        client.delete_collection(name=COLLECTION_NAME)
        print(f"   - Deleted existing collection: {COLLECTION_NAME}")
    except Exception:
        pass
    
    # Create new collection
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"description": "Clinical guidelines for diagnostic support"}
    )
    
    # Prepare documents for ChromaDB
    texts = [chunk.page_content for chunk in chunks]
    metadatas = [chunk.metadata for chunk in chunks]
    ids = [f"doc_{i}" for i in range(len(chunks))]
    
    # Generate embeddings and add to collection
    print(f"   - Generating embeddings for {len(chunks)} chunks...")
    print(f"   - Processing in batches to respect API rate limits (100 requests/minute)...")
    
    # Process in smaller batches with delay to respect rate limits
    # Free tier: 100 requests per minute
    batch_size = 50  # Process 50 chunks at a time
    import time
    
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        end_idx = min(i + batch_size, len(texts))
        batch_texts = texts[i:end_idx]
        
        batch_num = i//batch_size + 1
        total_batches = (len(texts)-1)//batch_size + 1
        print(f"   - Processing batch {batch_num}/{total_batches} ({len(batch_texts)} chunks)...")
        
        # Generate embeddings for this batch
        batch_embeddings = embeddings.embed_documents(batch_texts)
        all_embeddings.extend(batch_embeddings)
        
        # Add delay between batches to respect rate limits (except for last batch)
        # Wait 60 seconds to ensure we don't exceed 100 requests per minute
        if end_idx < len(texts):
            print(f"   - Waiting 60 seconds to respect API rate limits...")
            time.sleep(60)
    
    # Add to ChromaDB in batches
    print(f"   - Storing vectors in ChromaDB...")
    storage_batch_size = 100
    for i in range(0, len(chunks), storage_batch_size):
        end_idx = min(i + storage_batch_size, len(chunks))
        collection.add(
            documents=texts[i:end_idx],
            embeddings=all_embeddings[i:end_idx],
            metadatas=metadatas[i:end_idx],
            ids=ids[i:end_idx]
        )
        print(f"   - Stored batch {i//storage_batch_size + 1}/{(len(chunks)-1)//storage_batch_size + 1}")
    
    print(f"✓ Successfully stored {len(chunks)} vectors in ChromaDB")
    
    # Verification
    print(f"\n" + "=" * 60)
    print("Verification")
    print("=" * 60)
    collection_count = collection.count()
    print(f"✓ Collection '{COLLECTION_NAME}' contains {collection_count} documents")
    print(f"✓ Database location: {os.path.abspath(CHROMA_DB_DIR)}")
    
    print(f"\n{'='*60}")
    print("✓ Ingestion completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    try:
        initialize_chromadb()
    except Exception as e:
        print(f"\n❌ Error during ingestion: {str(e)}")
        raise
